// Matrix-free GPU exact diagonalization primitives for generalized (correlated-hopping) Hubbard clusters.
//
// H = -sum_{bonds k=(i,j), sigma} w_k(n_{i,sbar}, n_{j,sbar}) (c^dag_{i s} c_{j s} + h.c.) + U sum_i n_iup n_idn,
// w_k(ni, nj) = c0 + c1 (ni + nj) + c2 ni nj  (c0 = t_AA, c1 = t_AB - t_AA, c2 = t_AA - 2 t_AB + t_BB, times the
// boundary sign of the bond).
// Twisted boundaries (complex mode, set_model with phases): the bond term is -w_k (s_k c^dag_i c_j + s_k^* c^dag_j c_i)
// with complex s_k, c0..c2 unscaled. Complex vectors are interleaved (re, im), so a DVec holds 2 dim doubles and the
// real dot() over them is Re<x|y>, which is all Lanczos needs for Hermitian H.
//
// Basis: |a, b> = prod_{i in a} c^dag_{i up} prod_{j in b} c^dag_{j dn} |vac> (all up modes first, ascending site),
// a, b ranked in increasing integer order (= colex rank). A vector is stored row-major, psi[a * Dd + b].
// The Lanczos logic lives in Python (ed2d.py); this module provides vectors, H|x>, and the seed operators
// sum_j coef_j o_j^(dag) |x> for o = c, q = c(2 n_sbar - 1), e = c(1 - n_sbar), d = c n_sbar (either spin).
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/inner_product.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); \
    } while (0)

constexpr int MAXL = 31, MAXB = 256, BLOCK = 256;

__constant__ int c_bi[MAXB], c_bj[MAXB];
__constant__ double c_c0[MAXB], c_c1[MAXB], c_c2[MAXB], c_sre[MAXB], c_sim[MAXB];
__constant__ uint32_t c_binom[MAXL + 1][MAXL + 1];

static uint32_t h_binom[MAXL + 1][MAXL + 1];
static int g_L = 0, g_model = 0;
static bool g_cplx = false;
static std::vector<int> g_bi, g_bj;

static uint32_t hrank(uint32_t c) {
    uint32_t r = 0;
    for (int k = 1; c; ++k, c &= c - 1) r += h_binom[__builtin_ctz(c)][k];
    return r;
}

__device__ __forceinline__ uint32_t drank(uint32_t c) {
    uint32_t r = 0;
    for (int k = 1; c; ++k, c &= c - 1) r += c_binom[__ffs(c) - 1][k];
    return r;
}

// ---------------------------------------------------------------- device vector
struct DVec {
    double *p = nullptr;
    size_t n = 0;
    explicit DVec(size_t n_) : n(n_) {
        CK(cudaMalloc(&p, n * sizeof(double)));
        CK(cudaMemset(p, 0, n * sizeof(double)));
    }
    ~DVec() { cudaFree(p); }
    DVec(const DVec &) = delete;
    DVec &operator=(const DVec &) = delete;
};

__global__ void k_random(double *x, size_t n, uint64_t seed) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t z = (i + 1) * 0x9E3779B97F4A7C15ull + seed * 0xBF58476D1CE4E5B9ull;   // splitmix64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    x[i] = (double)(z >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}

__global__ void k_axpy(double *y, const double *x, double a, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

__global__ void k_scale(double *y, double a, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] *= a;
}

static unsigned nblk(size_t n) { return (unsigned)((n + BLOCK - 1) / BLOCK); }

static double dot(const DVec &x, const DVec &y) {
    if (x.n != y.n) throw std::runtime_error("dot: size mismatch");
    auto px = thrust::device_pointer_cast(x.p), py_ = thrust::device_pointer_cast(y.p);
    return thrust::inner_product(px, px + x.n, py_, 0.0);
}

static void axpy(DVec &y, double a, const DVec &x) {
    if (x.n != y.n) throw std::runtime_error("axpy: size mismatch");
    k_axpy<<<nblk(y.n), BLOCK>>>(y.p, x.p, a, y.n);
    CK(cudaGetLastError());
}

static void scale(DVec &y, double a) {
    k_scale<<<nblk(y.n), BLOCK>>>(y.p, a, y.n);
    CK(cudaGetLastError());
}

static void copy(DVec &y, const DVec &x) {
    if (x.n != y.n) throw std::runtime_error("copy: size mismatch");
    CK(cudaMemcpy(y.p, x.p, x.n * sizeof(double), cudaMemcpyDeviceToDevice));
}

// ---------------------------------------------------------------- one spin species: configurations and hop table
struct Spin {
    int n = 0;
    uint32_t D = 0;
    std::vector<uint32_t> conf;
    uint32_t *d_conf = nullptr;
    int *d_row = nullptr, *d_src = nullptr, *d_code = nullptr;   // CSR over target; code = sign | bond<<1 | i<<9 | j<<14 | dir<<19

    Spin(int L, int n_) : n(n_) {
        if (n < 0 || n > L) throw std::runtime_error("Spin: bad particle number");
        if (n == 0) conf.push_back(0);
        else
            for (uint32_t c = (1u << n) - 1; c < (1u << L); ) {   // Gosper: increasing order
                conf.push_back(c);
                uint32_t t = c | (c - 1);
                uint64_t nx = (uint64_t)(t + 1) | (((~t & -~t) - 1) >> (__builtin_ctz(c) + 1));
                if (nx >= (1ull << L)) break;
                c = (uint32_t)nx;
            }
        D = conf.size();
        for (uint32_t i = 0; i < D; ++i)
            if (hrank(conf[i]) != i) throw std::runtime_error("Spin: rank mismatch");
        std::vector<int> cnt(D + 1, 0), tg, src, code;
        for (uint32_t s = 0; s < D; ++s) {
            uint32_t c = conf[s];
            for (size_t k = 0; k < g_bi.size(); ++k) {
                int i = g_bi[k], j = g_bj[k];
                if (((c >> i) ^ (c >> j)) & 1) {
                    int lo = i < j ? i : j, hi = i < j ? j : i;
                    uint32_t between = ((1u << hi) - 1) ^ ((1u << (lo + 1)) - 1);
                    uint32_t t = c ^ (1u << i) ^ (1u << j);
                    tg.push_back(hrank(t));
                    src.push_back(s);
                    int dir = (c >> i) & 1;                     // 0: c^dag_i c_j, 1: c^dag_j c_i
                    code.push_back((__builtin_popcount(c & between) & 1) | ((int)k << 1) | (i << 9) | (j << 14) |
                                   (dir << 19));
                }
            }
        }
        for (int t : tg) cnt[t + 1]++;
        for (uint32_t a = 0; a < D; ++a) cnt[a + 1] += cnt[a];
        std::vector<int> pos(cnt.begin(), cnt.end() - 1), s2(src.size()), c2(src.size());
        for (size_t e = 0; e < tg.size(); ++e) {
            int p = pos[tg[e]]++;
            s2[p] = src[e];
            c2[p] = code[e];
        }
        CK(cudaMalloc(&d_conf, D * sizeof(uint32_t)));
        CK(cudaMalloc(&d_row, (D + 1) * sizeof(int)));
        CK(cudaMalloc(&d_src, std::max<size_t>(1, s2.size()) * sizeof(int)));
        CK(cudaMalloc(&d_code, std::max<size_t>(1, c2.size()) * sizeof(int)));
        CK(cudaMemcpy(d_conf, conf.data(), D * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_row, cnt.data(), (D + 1) * sizeof(int), cudaMemcpyHostToDevice));
        if (!s2.empty()) {
            CK(cudaMemcpy(d_src, s2.data(), s2.size() * sizeof(int), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_code, c2.data(), c2.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
    }
    ~Spin() {
        cudaFree(d_conf);
        cudaFree(d_row);
        cudaFree(d_src);
        cudaFree(d_code);
    }
    Spin(const Spin &) = delete;
    Spin &operator=(const Spin &) = delete;
};

struct Sector {
    int nup, ndn, model;
    std::unique_ptr<Spin> up, dn;
    Sector(int nup_, int ndn_) : nup(nup_), ndn(ndn_), model(g_model) {
        if (!g_L) throw std::runtime_error("call set_model first");
        up = std::make_unique<Spin>(g_L, nup);
        dn = std::make_unique<Spin>(g_L, ndn);
    }
    size_t dim() const { return (size_t)up->D * dn->D; }
};

// ---------------------------------------------------------------- kernels
// One block covers part of one row a (fixed up configuration). Bond weights are tabulated per block in shared
// memory so each hop costs one shared load and one FP64 FMA (GeForce FP64 runs at 1/64 of FP32):
// wU[4k + 2 n_i + n_j] for up hops (occupations of the down configuration), wD[k] for down hops (row's up config).
__global__ void k_hmul(const double *__restrict__ x, double *__restrict__ y, uint32_t Du, uint32_t Dd,
                       const uint32_t *__restrict__ cu, const uint32_t *__restrict__ cd,
                       const int *__restrict__ ru, const int *__restrict__ su, const int *__restrict__ ku,
                       const int *__restrict__ rd, const int *__restrict__ sd, const int *__restrict__ kd,
                       int nb, double U, double shift) {
    extern __shared__ double sw[];
    double *wU = sw, *wD = sw + 4 * nb;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= Du) return;                                        // uniform over the block
    uint32_t ua = cu[a];
    for (int t = threadIdx.x; t < 5 * nb; t += blockDim.x) {
        int k = t < 4 * nb ? t >> 2 : t - 4 * nb;
        int ni = t < 4 * nb ? (t >> 1) & 1 : (ua >> c_bi[k]) & 1;
        int nj = t < 4 * nb ? t & 1 : (ua >> c_bj[k]) & 1;
        sw[t] = c_c0[k] + c_c1[k] * (ni + nj) + c_c2[k] * (ni & nj);
    }
    __syncthreads();
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= Dd) return;
    uint32_t db = cd[b];
    size_t row = (size_t)a * Dd;
    double acc = (U * __popc(ua & db) + shift) * x[row + b];
    for (int e = ru[a]; e < ru[a + 1]; ++e) {                  // up hops: weight from down occupations
        int code = ku[e];
        int idx = ((code >> 1) & 0xff) << 2 | ((db >> ((code >> 9) & 31)) & 1) << 1 | ((db >> ((code >> 14) & 31)) & 1);
        double w = wU[idx];
        acc = fma((code & 1) ? w : -w, x[(size_t)su[e] * Dd + b], acc);
    }
    for (int f = rd[b]; f < rd[b + 1]; ++f) {                  // down hops: weight from up occupations
        int code = kd[f];
        double w = wD[(code >> 1) & 0xff];
        acc = fma((code & 1) ? w : -w, x[row + sd[f]], acc);
    }
    y[row + b] = acc;
}

// y(target) = sum_j coef_j f_kind(n_{j,dn}) c^dag_{j,up} x (add) or c_{j,up} x (remove), gathered per target element.
__global__ void k_op(const double *__restrict__ x, double *__restrict__ y, uint32_t DuT, uint32_t Dd,
                     const uint32_t *__restrict__ cuT, const uint32_t *__restrict__ cd,
                     const double *__restrict__ coef, int L, int kind, int add,
                     const int *__restrict__ nbr, int same) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= DuT || b >= Dd) return;
    uint32_t ut = cuT[a], db = cd[b];
    double acc = 0.0;
    for (int j = 0; j < L; ++j) {
        int in_t = (ut >> j) & 1;
        if (in_t != add) continue;           // add: j occupied in target; remove: j empty in target
        int m = nbr[j];
        int nd = same ? (ut >> m) & 1 : (db >> m) & 1;
        double f = kind == 0 ? 1.0 : kind == 1 ? 2.0 * nd - 1.0 : kind == 2 ? 1.0 - nd : (double)nd;
        if (f == 0.0) continue;
        double s = (__popc(ut & ((1u << j) - 1)) & 1) ? -1.0 : 1.0;
        acc += coef[j] * s * f * x[(size_t)drank(ut ^ (1u << j)) * Dd + b];
    }
    y[(size_t)a * Dd + b] = acc;
}

// Down-spin version: o_{j,dn} with f_kind(n_{j,up}); the up configuration is unchanged, the down one gains or loses j.
// The operator passes all up modes, hence the sector sign gsign = (-1)^{N_up}. Source rows have length DdS.
__global__ void k_op_dn(const double *__restrict__ x, double *__restrict__ y, uint32_t Du, uint32_t DdT, uint32_t DdS,
                        const uint32_t *__restrict__ cu, const uint32_t *__restrict__ cdT,
                        const double *__restrict__ coef, int L, int kind, int add, double gsign,
                        const int *__restrict__ nbr, int same) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= Du || b >= DdT) return;
    uint32_t ua = cu[a], bt = cdT[b];
    double acc = 0.0;
    for (int j = 0; j < L; ++j) {
        if (((bt >> j) & 1) != add) continue;
        int m = nbr[j];
        int nu = same ? (bt >> m) & 1 : (ua >> m) & 1;
        double f = kind == 0 ? 1.0 : kind == 1 ? 2.0 * nu - 1.0 : kind == 2 ? 1.0 - nu : (double)nu;
        if (f == 0.0) continue;
        double s = (__popc(bt & ((1u << j) - 1)) & 1) ? -1.0 : 1.0;
        acc += coef[j] * s * f * x[(size_t)a * DdS + drank(bt ^ (1u << j))];
    }
    y[(size_t)a * DdT + b] = gsign * acc;
}

// Complex (twisted-boundary) versions. Shared memory: wU[4 nb], wD[nb], phase (re, im)[nb].
__global__ void k_hmul_c(const double2 *__restrict__ x, double2 *__restrict__ y, uint32_t Du, uint32_t Dd,
                         const uint32_t *__restrict__ cu, const uint32_t *__restrict__ cd,
                         const int *__restrict__ ru, const int *__restrict__ su, const int *__restrict__ ku,
                         const int *__restrict__ rd, const int *__restrict__ sd, const int *__restrict__ kd,
                         int nb, double U, double shift) {
    extern __shared__ double sw[];
    double *wU = sw, *wD = sw + 4 * nb, *pre = sw + 5 * nb, *pim = sw + 6 * nb;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= Du) return;
    uint32_t ua = cu[a];
    for (int t = threadIdx.x; t < 5 * nb; t += blockDim.x) {
        int k = t < 4 * nb ? t >> 2 : t - 4 * nb;
        int ni = t < 4 * nb ? (t >> 1) & 1 : (ua >> c_bi[k]) & 1;
        int nj = t < 4 * nb ? t & 1 : (ua >> c_bj[k]) & 1;
        sw[t] = c_c0[k] + c_c1[k] * (ni + nj) + c_c2[k] * (ni & nj);
    }
    for (int k = threadIdx.x; k < nb; k += blockDim.x) {
        pre[k] = c_sre[k];
        pim[k] = c_sim[k];
    }
    __syncthreads();
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= Dd) return;
    uint32_t db = cd[b];
    size_t row = (size_t)a * Dd;
    double d = U * __popc(ua & db) + shift;
    double2 xv = x[row + b];
    double ar = d * xv.x, ai = d * xv.y;
    for (int e = ru[a]; e < ru[a + 1]; ++e) {
        int code = ku[e], k = (code >> 1) & 0xff;
        double w = wU[k << 2 | ((db >> ((code >> 9) & 31)) & 1) << 1 | ((db >> ((code >> 14) & 31)) & 1)];
        w = (code & 1) ? w : -w;
        double tr = w * pre[k], ti = w * ((code >> 19) & 1 ? -pim[k] : pim[k]);
        double2 xs = x[(size_t)su[e] * Dd + b];
        ar = fma(tr, xs.x, fma(-ti, xs.y, ar));
        ai = fma(tr, xs.y, fma(ti, xs.x, ai));
    }
    for (int f = rd[b]; f < rd[b + 1]; ++f) {
        int code = kd[f], k = (code >> 1) & 0xff;
        double w = (code & 1) ? wD[k] : -wD[k];
        double tr = w * pre[k], ti = w * ((code >> 19) & 1 ? -pim[k] : pim[k]);
        double2 xs = x[row + sd[f]];
        ar = fma(tr, xs.x, fma(-ti, xs.y, ar));
        ai = fma(tr, xs.y, fma(ti, xs.x, ai));
    }
    y[row + b] = make_double2(ar, ai);
}

__global__ void k_op_c(const double2 *__restrict__ x, double2 *__restrict__ y, uint32_t DuT, uint32_t Dd,
                       const uint32_t *__restrict__ cuT, const uint32_t *__restrict__ cd,
                       const double2 *__restrict__ coef, int L, int kind, int add,
                       const int *__restrict__ nbr, int same) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= DuT || b >= Dd) return;
    uint32_t ut = cuT[a], db = cd[b];
    double ar = 0.0, ai = 0.0;
    for (int j = 0; j < L; ++j) {
        if (((ut >> j) & 1) != add) continue;
        int m = nbr[j];
        int nd = same ? (ut >> m) & 1 : (db >> m) & 1;
        double f = kind == 0 ? 1.0 : kind == 1 ? 2.0 * nd - 1.0 : kind == 2 ? 1.0 - nd : (double)nd;
        if (f == 0.0) continue;
        f *= (__popc(ut & ((1u << j) - 1)) & 1) ? -1.0 : 1.0;
        double2 xs = x[(size_t)drank(ut ^ (1u << j)) * Dd + b], cj = coef[j];
        ar += f * (cj.x * xs.x - cj.y * xs.y);
        ai += f * (cj.x * xs.y + cj.y * xs.x);
    }
    y[(size_t)a * Dd + b] = make_double2(ar, ai);
}

__global__ void k_op_dn_c(const double2 *__restrict__ x, double2 *__restrict__ y, uint32_t Du, uint32_t DdT,
                          uint32_t DdS, const uint32_t *__restrict__ cu, const uint32_t *__restrict__ cdT,
                          const double2 *__restrict__ coef, int L, int kind, int add, double gsign,
                          const int *__restrict__ nbr, int same) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= Du || b >= DdT) return;
    uint32_t ua = cu[a], bt = cdT[b];
    double ar = 0.0, ai = 0.0;
    for (int j = 0; j < L; ++j) {
        if (((bt >> j) & 1) != add) continue;
        int m = nbr[j];
        int nu = same ? (bt >> m) & 1 : (ua >> m) & 1;
        double f = kind == 0 ? 1.0 : kind == 1 ? 2.0 * nu - 1.0 : kind == 2 ? 1.0 - nu : (double)nu;
        if (f == 0.0) continue;
        f *= (__popc(bt & ((1u << j) - 1)) & 1) ? -gsign : gsign;
        double2 xs = x[(size_t)a * DdS + drank(bt ^ (1u << j))], cj = coef[j];
        ar += f * (cj.x * xs.x - cj.y * xs.y);
        ai += f * (cj.x * xs.y + cj.y * xs.x);
    }
    y[(size_t)a * DdT + b] = make_double2(ar, ai);
}

// Spin-flip dressed field (spin up only): o_j = c_{j,dn} S^-_m = c_{j,dn} c^dag_{m,dn} c_{m,up}, m = nbr[j] != j.
// Same sector change as c_{j,up}. Fock order: all up modes, then all down modes. For a configuration (u, d) AFTER o_j
// (m up empty, m down filled, j down empty) the sign of <u,d| o_j |u|m, d^m^j> is
// (-1)^{#u below m + #d below m + [j < m] + #d below j}; the two passes of c_dn over the up string cancel.
// add = 0: y = sum_j coef_j o_j x; add = 1: y = sum_j coef_j o_j^dag x (gather over the target).
__device__ __forceinline__ bool sf_pair(uint32_t ut, uint32_t bt, int j, int m, int add, uint32_t &us, uint32_t &bs,
                                        double &s) {
    uint32_t M = 1u << m, J = 1u << j, u, d;
    if (!add) {
        if ((ut & M) || !(bt & M) || (bt & J)) return false;
        us = ut | M;
        bs = bt ^ M ^ J;
        u = ut;
        d = bt;
    } else {
        if (!(ut & M) || (bt & M) || !(bt & J)) return false;
        us = ut ^ M;
        bs = bt ^ M ^ J;
        u = us;
        d = bs;
    }
    int p = __popc(u & (M - 1)) + __popc(d & (M - 1)) + (j < m) + __popc(d & (J - 1));
    s = (p & 1) ? -1.0 : 1.0;
    return true;
}

__global__ void k_sf(const double *__restrict__ x, double *__restrict__ y, uint32_t DuT, uint32_t Dd,
                     const uint32_t *__restrict__ cuT, const uint32_t *__restrict__ cd,
                     const double *__restrict__ coef, int L, int add, const int *__restrict__ nbr) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= DuT || b >= Dd) return;
    uint32_t ut = cuT[a], bt = cd[b], us, bs;
    double acc = 0.0, s;
    for (int j = 0; j < L; ++j)
        if (sf_pair(ut, bt, j, nbr[j], add, us, bs, s))
            acc += coef[j] * s * x[(size_t)drank(us) * Dd + drank(bs)];
    y[(size_t)a * Dd + b] = acc;
}

__global__ void k_sf_c(const double2 *__restrict__ x, double2 *__restrict__ y, uint32_t DuT, uint32_t Dd,
                       const uint32_t *__restrict__ cuT, const uint32_t *__restrict__ cd,
                       const double2 *__restrict__ coef, int L, int add, const int *__restrict__ nbr) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= DuT || b >= Dd) return;
    uint32_t ut = cuT[a], bt = cd[b], us, bs;
    double ar = 0.0, ai = 0.0, s;
    for (int j = 0; j < L; ++j)
        if (sf_pair(ut, bt, j, nbr[j], add, us, bs, s)) {
            double2 xs = x[(size_t)drank(us) * Dd + drank(bs)], cj = coef[j];
            ar += s * (cj.x * xs.x - cj.y * xs.y);
            ai += s * (cj.x * xs.y + cj.y * xs.x);
        }
    y[(size_t)a * Dd + b] = make_double2(ar, ai);
}

// Site permutation with per-site phases (a cluster translation in the boundary-twist gauge): T c^dag_{i s} T^-1 =
// ph_i c^dag_{perm[i] s}, T|vac> = |vac>. Gather over the target: the source configuration is the preimage, and
// T|u, d> = sgn(u) sgn(d) prod_{i in u} ph_i prod_{i in d} ph_i |perm u, perm d> (sgn: parity of the reordering).
struct TransArgs {
    int perm[MAXL], pinv[MAXL];
    double phr[MAXL], phi[MAXL];
    double sr, si;                                               // overall factor
};

__device__ __forceinline__ uint32_t trans_src(uint32_t ct, const TransArgs &T, int &par, double &pr, double &pi) {
    uint32_t c = 0;
    for (uint32_t t = ct; t; t &= t - 1) c |= 1u << T.pinv[__ffs(t) - 1];
    uint32_t o = 0;
    int p = 0;
    for (uint32_t t = c; t; t &= t - 1) {                        // source sites ascending, images in that order
        int i = __ffs(t) - 1, q = T.perm[i];
        p += __popc(o >> q);
        o |= 1u << q;
        double r = pr * T.phr[i] - pi * T.phi[i];
        pi = pr * T.phi[i] + pi * T.phr[i];
        pr = r;
    }
    par ^= p & 1;
    return c;
}

__global__ void k_trans(const double *__restrict__ x, double *__restrict__ y, uint32_t Du, uint32_t Dd,
                        const uint32_t *__restrict__ cu, const uint32_t *__restrict__ cd, TransArgs T) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= Du || b >= Dd) return;
    int par = 0;
    double pr = T.sr, pi = 0.0;                                   // real mode: all phases real
    uint32_t u = trans_src(cu[a], T, par, pr, pi), d = trans_src(cd[b], T, par, pr, pi);
    y[(size_t)a * Dd + b] = (par ? -pr : pr) * x[(size_t)drank(u) * Dd + drank(d)];
}

__global__ void k_trans_c(const double2 *__restrict__ x, double2 *__restrict__ y, uint32_t Du, uint32_t Dd,
                          const uint32_t *__restrict__ cu, const uint32_t *__restrict__ cd, TransArgs T) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= Du || b >= Dd) return;
    int par = 0;
    double pr = T.sr, pi = T.si;
    uint32_t u = trans_src(cu[a], T, par, pr, pi), d = trans_src(cd[b], T, par, pr, pi);
    if (par) {
        pr = -pr;
        pi = -pi;
    }
    double2 xs = x[(size_t)drank(u) * Dd + drank(d)];
    y[(size_t)a * Dd + b] = make_double2(pr * xs.x - pi * xs.y, pr * xs.y + pi * xs.x);
}

struct Add {
    __host__ __device__ double operator()(double a, double b) const { return a + b; }
};

struct ImMul {                                                   // Im(conj(a) b)
    __host__ __device__ double operator()(const double2 &a, const double2 &b) const { return a.x * b.y - a.y * b.x; }
};

static dim3 grid2(uint32_t Du, uint32_t Dd) {
    uint32_t gy = Du < 65535 ? Du : 65535;
    return dim3((Dd + BLOCK - 1) / BLOCK, gy, (Du + gy - 1) / gy);
}

// ---------------------------------------------------------------- host API
static void set_model(int L, py::array_t<int> bi, py::array_t<int> bj, py::array_t<double> c0,
                      py::array_t<double> c1, py::array_t<double> c2, py::object sre, py::object sim) {
    if (L < 1 || L > MAXL) throw std::runtime_error("L out of range");
    size_t nb = bi.size();
    if (nb > MAXB || bj.size() != nb || c0.size() != nb || c1.size() != nb || c2.size() != nb)
        throw std::runtime_error("bad bond arrays");
    g_cplx = !sre.is_none();
    std::vector<double> pr(nb, 1.0), pi(nb, 0.0);
    if (g_cplx) {
        auto r = sre.cast<py::array_t<double>>(), i = sim.cast<py::array_t<double>>();
        if ((size_t)r.size() != nb || (size_t)i.size() != nb) throw std::runtime_error("bad phase arrays");
        pr.assign(r.data(), r.data() + nb);
        pi.assign(i.data(), i.data() + nb);
    }
    CK(cudaMemcpyToSymbol(c_sre, pr.data(), nb * sizeof(double)));
    CK(cudaMemcpyToSymbol(c_sim, pi.data(), nb * sizeof(double)));
    for (int n = 0; n <= MAXL; ++n)
        for (int k = 0; k <= MAXL; ++k) {
            double v = 1;
            for (int t = 0; t < k; ++t) v = v * (n - t) / (t + 1);
            h_binom[n][k] = k > n ? 0 : (uint32_t)std::llround(v);
        }
    g_bi.assign(bi.data(), bi.data() + nb);
    g_bj.assign(bj.data(), bj.data() + nb);
    for (size_t k = 0; k < nb; ++k)
        if (g_bi[k] == g_bj[k] || g_bi[k] < 0 || g_bj[k] < 0 || g_bi[k] >= L || g_bj[k] >= L)
            throw std::runtime_error("bad bond");
    CK(cudaMemcpyToSymbol(c_binom, h_binom, sizeof(h_binom)));
    CK(cudaMemcpyToSymbol(c_bi, g_bi.data(), nb * sizeof(int)));
    CK(cudaMemcpyToSymbol(c_bj, g_bj.data(), nb * sizeof(int)));
    CK(cudaMemcpyToSymbol(c_c0, c0.data(), nb * sizeof(double)));
    CK(cudaMemcpyToSymbol(c_c1, c1.data(), nb * sizeof(double)));
    CK(cudaMemcpyToSymbol(c_c2, c2.data(), nb * sizeof(double)));
    g_L = L;
    ++g_model;
}

static void check_sector(const Sector &s) {
    if (s.model != g_model) throw std::runtime_error("sector built for a different model");
}

static size_t ndoubles(const Sector &s) { return s.dim() * (g_cplx ? 2 : 1); }

static void hmul(const Sector &s, const DVec &x, DVec &y, double U, double shift) {
    check_sector(s);
    if (x.n != ndoubles(s) || y.n != ndoubles(s) || x.p == y.p) throw std::runtime_error("hmul: bad vectors");
    int nb = (int)g_bi.size();
    if (g_cplx)
        k_hmul_c<<<grid2(s.up->D, s.dn->D), BLOCK, 7 * nb * sizeof(double)>>>(
            (const double2 *)x.p, (double2 *)y.p, s.up->D, s.dn->D, s.up->d_conf, s.dn->d_conf, s.up->d_row,
            s.up->d_src, s.up->d_code, s.dn->d_row, s.dn->d_src, s.dn->d_code, nb, U, shift);
    else
        k_hmul<<<grid2(s.up->D, s.dn->D), BLOCK, 5 * nb * sizeof(double)>>>(
            x.p, y.p, s.up->D, s.dn->D, s.up->d_conf, s.dn->d_conf, s.up->d_row, s.up->d_src, s.up->d_code,
            s.dn->d_row, s.dn->d_src, s.dn->d_code, nb, U, shift);
    CK(cudaGetLastError());
}

static void apply_op(const Sector &src, const Sector &tgt, const DVec &x, DVec &y,
                     py::array_t<std::complex<double>> coef, int kind, bool add, int spin, py::object nb, bool same) {
    check_sector(src);
    check_sector(tgt);
    int dn = add ? 1 : -1;
    if (spin == 0 ? (tgt.ndn != src.ndn || tgt.nup != src.nup + dn) : (tgt.nup != src.nup || tgt.ndn != src.ndn + dn))
        throw std::runtime_error("apply_op: sectors");
    if (spin != 0 && spin != 1) throw std::runtime_error("apply_op: spin must be 0 (up) or 1 (down)");
    if (x.n != ndoubles(src) || y.n != ndoubles(tgt) || (int)coef.size() != g_L || kind < 0 || kind > 4)
        throw std::runtime_error("apply_op: bad arguments");
    if (kind == 4 && spin != 0) throw std::runtime_error("apply_op: spin-flip field (kind 4) is spin up only");
    std::vector<double> h(2 * g_L);
    for (int j = 0; j < g_L; ++j) {
        h[2 * j] = coef.data()[j].real();
        h[2 * j + 1] = coef.data()[j].imag();
        if (!g_cplx && h[2 * j + 1] != 0.0) throw std::runtime_error("apply_op: complex coef in real mode");
    }
    std::vector<int> hnb(g_L);
    for (int j = 0; j < g_L; ++j) hnb[j] = j;
    if (!nb.is_none()) {
        auto a = nb.cast<py::array_t<int, py::array::c_style | py::array::forcecast>>();
        if ((int)a.size() != g_L) throw std::runtime_error("apply_op: nb must have length L");
        for (int j = 0; j < g_L; ++j) hnb[j] = a.data()[j];
    }
    for (int j = 0; j < g_L; ++j) {
        if (hnb[j] < 0 || hnb[j] >= g_L) throw std::runtime_error("apply_op: nb out of range");
        if ((same || kind == 4) && hnb[j] == j) throw std::runtime_error("apply_op: this dressing needs nb[j] != j");
    }
    int *d_nb;
    CK(cudaMalloc(&d_nb, g_L * sizeof(int)));
    CK(cudaMemcpy(d_nb, hnb.data(), g_L * sizeof(int), cudaMemcpyHostToDevice));
    int sm = same ? 1 : 0;
    double *d_coef;
    CK(cudaMalloc(&d_coef, 2 * g_L * sizeof(double)));
    double gsign = (src.nup & 1) ? -1.0 : 1.0;
    if (g_cplx) {
        CK(cudaMemcpy(d_coef, h.data(), 2 * g_L * sizeof(double), cudaMemcpyHostToDevice));
        if (kind == 4)
            k_sf_c<<<grid2(tgt.up->D, tgt.dn->D), BLOCK>>>((const double2 *)x.p, (double2 *)y.p, tgt.up->D, tgt.dn->D,
                                                          tgt.up->d_conf, tgt.dn->d_conf, (const double2 *)d_coef, g_L,
                                                          add ? 1 : 0, d_nb);
        else if (spin == 0)
            k_op_c<<<grid2(tgt.up->D, tgt.dn->D), BLOCK>>>((const double2 *)x.p, (double2 *)y.p, tgt.up->D,
                                                          tgt.dn->D, tgt.up->d_conf, tgt.dn->d_conf,
                                                          (const double2 *)d_coef, g_L, kind, add ? 1 : 0, d_nb, sm);
        else
            k_op_dn_c<<<grid2(tgt.up->D, tgt.dn->D), BLOCK>>>((const double2 *)x.p, (double2 *)y.p, tgt.up->D,
                                                             tgt.dn->D, src.dn->D, tgt.up->d_conf, tgt.dn->d_conf,
                                                             (const double2 *)d_coef, g_L, kind, add ? 1 : 0, gsign, d_nb, sm);
    } else {
        for (int j = 0; j < g_L; ++j) h[j] = h[2 * j];
        CK(cudaMemcpy(d_coef, h.data(), g_L * sizeof(double), cudaMemcpyHostToDevice));
        if (kind == 4)
            k_sf<<<grid2(tgt.up->D, tgt.dn->D), BLOCK>>>(x.p, y.p, tgt.up->D, tgt.dn->D, tgt.up->d_conf,
                                                        tgt.dn->d_conf, d_coef, g_L, add ? 1 : 0, d_nb);
        else if (spin == 0)
            k_op<<<grid2(tgt.up->D, tgt.dn->D), BLOCK>>>(x.p, y.p, tgt.up->D, tgt.dn->D, tgt.up->d_conf,
                                                        tgt.dn->d_conf, d_coef, g_L, kind, add ? 1 : 0, d_nb, sm);
        else
            k_op_dn<<<grid2(tgt.up->D, tgt.dn->D), BLOCK>>>(x.p, y.p, tgt.up->D, tgt.dn->D, src.dn->D,
                                                           tgt.up->d_conf, tgt.dn->d_conf, d_coef, g_L, kind,
                                                           add ? 1 : 0, gsign, d_nb, sm);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    cudaFree(d_coef);
    cudaFree(d_nb);
}

// y = scale T x for the site permutation perm with per-site phases ph (T c^dag_i T^-1 = ph_i c^dag_{perm[i]}, both spins).
static void apply_trans(const Sector &s, const DVec &x, DVec &y, py::array_t<int, py::array::c_style | py::array::forcecast> perm,
                        py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> ph,
                        std::complex<double> scale) {
    check_sector(s);
    if (x.n != ndoubles(s) || y.n != ndoubles(s) || x.p == y.p) throw std::runtime_error("apply_trans: bad vectors");
    if ((int)perm.size() != g_L || (int)ph.size() != g_L) throw std::runtime_error("apply_trans: perm and ph need length L");
    TransArgs T{};
    std::vector<int> seen(g_L, 0);
    for (int i = 0; i < g_L; ++i) {
        int q = perm.data()[i];
        if (q < 0 || q >= g_L || seen[q]++) throw std::runtime_error("apply_trans: perm is not a permutation");
        T.perm[i] = q;
        T.pinv[q] = i;
        T.phr[i] = ph.data()[i].real();
        T.phi[i] = ph.data()[i].imag();
        if (!g_cplx && T.phi[i] != 0.0) throw std::runtime_error("apply_trans: complex phase in real mode");
    }
    T.sr = scale.real();
    T.si = scale.imag();
    if (!g_cplx && T.si != 0.0) throw std::runtime_error("apply_trans: complex scale in real mode");
    if (g_cplx)
        k_trans_c<<<grid2(s.up->D, s.dn->D), BLOCK>>>((const double2 *)x.p, (double2 *)y.p, s.up->D, s.dn->D, s.up->d_conf,
                                                     s.dn->d_conf, T);
    else
        k_trans<<<grid2(s.up->D, s.dn->D), BLOCK>>>(x.p, y.p, s.up->D, s.dn->D, s.up->d_conf, s.dn->d_conf, T);
    CK(cudaGetLastError());
}

// <x|y> as (Re, Im); Im = 0 in real mode.
static py::tuple dotc(const DVec &x, const DVec &y) {
    double re = dot(x, y), im = 0.0;
    if (g_cplx) {
        auto px = thrust::device_pointer_cast((const double2 *)x.p), py_ = thrust::device_pointer_cast((const double2 *)y.p);
        im = thrust::inner_product(px, px + x.n / 2, py_, 0.0, Add(), ImMul());
    }
    return py::make_tuple(re, im);
}

PYBIND11_MODULE(ed2d_gpu, m) {
    m.doc() = "Matrix-free GPU ED primitives for generalized Hubbard clusters";
    m.def("set_model", &set_model, py::arg("L"), py::arg("bi"), py::arg("bj"), py::arg("c0"), py::arg("c1"),
          py::arg("c2"), py::arg("sre") = py::none(), py::arg("sim") = py::none());
    m.def("scalar_doubles", []() { return g_cplx ? 2 : 1; }, "doubles per basis state (2 in complex mode)");
    m.def("mem_info", []() {
        size_t f, t;
        CK(cudaMemGetInfo(&f, &t));
        return py::make_tuple(f, t);
    });
    m.def("synchronize", []() { CK(cudaDeviceSynchronize()); });

    py::class_<DVec>(m, "DVec")
        .def(py::init<size_t>())
        .def_readonly("n", &DVec::n)
        .def("random", [](DVec &v, uint64_t seed) {
            k_random<<<nblk(v.n), BLOCK>>>(v.p, v.n, seed);
            CK(cudaGetLastError());
        })
        .def("zero", [](DVec &v) { CK(cudaMemset(v.p, 0, v.n * sizeof(double))); })
        .def("to_numpy", [](const DVec &v) {
            // explicit count and stride: a bare size_t argument binds to another array_t overload under numpy 2
            py::array_t<double> a(std::vector<py::ssize_t>{(py::ssize_t)v.n}, std::vector<py::ssize_t>{(py::ssize_t)sizeof(double)});
            CK(cudaMemcpy(a.mutable_data(), v.p, v.n * sizeof(double), cudaMemcpyDeviceToHost));
            return a;
        })
        .def("from_numpy", [](DVec &v, py::array_t<double, py::array::c_style | py::array::forcecast> a) {
            if ((size_t)a.size() != v.n) throw std::runtime_error("from_numpy: size mismatch");
            CK(cudaMemcpy(v.p, a.data(), v.n * sizeof(double), cudaMemcpyHostToDevice));
        });

    py::class_<Sector>(m, "Sector")
        .def(py::init<int, int>())
        .def_readonly("nup", &Sector::nup)
        .def_readonly("ndn", &Sector::ndn)
        .def_property_readonly("dim", &Sector::dim)
        .def_property_readonly("Du", [](const Sector &s) { return s.up->D; })
        .def_property_readonly("Dd", [](const Sector &s) { return s.dn->D; })
        .def_property_readonly("conf_up", [](const Sector &s) { return py::array_t<uint32_t>(s.up->D, s.up->conf.data()); })
        .def_property_readonly("conf_dn", [](const Sector &s) { return py::array_t<uint32_t>(s.dn->D, s.dn->conf.data()); });

    m.def("dot", &dot);
    m.def("dotc", &dotc, "<x|y> as (Re, Im) (Im = 0 in real mode)");
    m.def("apply_trans", &apply_trans,
          "y = scale T x, T c^dag_i T^-1 = ph_i c^dag_{perm[i]} (both spins; a translation in the twist gauge)",
          py::arg("sector"), py::arg("x"), py::arg("y"), py::arg("perm"), py::arg("ph"), py::arg("scale") = 1.0);
    m.def("axpy", &axpy, "y += a x", py::arg("y"), py::arg("a"), py::arg("x"));
    m.def("scale", &scale);
    m.def("copy", &copy, "y = x", py::arg("y"), py::arg("x"));
    m.def("hmul", &hmul, "y = (H + shift) x", py::arg("sector"), py::arg("x"), py::arg("y"), py::arg("U"),
          py::arg("shift") = 0.0);
    m.def("apply_op", &apply_op,
          "y = sum_j coef_j o_{j,spin}(^dag) x (complex coef); o_j = c_j f_kind(n_{m,s}) with kind 0 f = 1, 1 2n-1, "
          "2 1-n, 3 n; m = nb[j] (default j) and s the other spin, or the same spin if same=True (needs nb[j] != j); "
          "spin 0 up, 1 down; kind 4 (spin up only, nb[j] != j): o_j = c_{j,dn} S^-_m",
          py::arg("src"), py::arg("tgt"), py::arg("x"), py::arg("y"), py::arg("coef"), py::arg("kind"), py::arg("add"),
          py::arg("spin") = 0, py::arg("nb") = py::none(), py::arg("same") = false);
}
