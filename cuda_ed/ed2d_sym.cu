// Momentum-sector GPU exact diagonalization for generalized (correlated-hopping) Hubbard clusters: the basis is
// reduced by the translation group of the cluster, so each sector is ~1/N of the (N_up, N_dn) sector of ed2d_gpu.
//
// H = -sum_{bonds k=(i,j), sigma} w_k(n_{i,sbar}, n_{j,sbar}) (s_k c^dag_{i s} c_{j s} + h.c.) + U sum_i n_iup n_idn,
// w_k(ni, nj) = c0 + c1 (ni + nj) + c2 ni nj. Always complex: s_k is the bond phase in the uniform (periodic) gauge, in
// which a twist is spread over the bonds and plain site permutations are symmetries (ed2d_sym.py builds it).
//
// Group: set_group(perm), perm[t][i] = image of site i under translation t, perm[0] = identity. T_t c^dag_i T_t^-1 =
// c^dag_{perm[t][i]}, T_t|vac> = |vac>. Fock order as in ed2d_gpu: all up modes (ascending site), then all down modes,
// so T_t|u, d> = sgn(t, u) sgn(t, d) |t u, t d> with sgn the parity of the permutation of the occupied sites.
//
// Sector (N_up, N_dn, chi): states with T_t|psi> = chi[t]|psi> (chi[t] = e^{-i K.r_t} for total momentum K). Basis
// ("fixed up representative"): |a, d> with a the smallest up configuration of its orbit and d the smallest down
// configuration of its orbit under the stabilizer S_a of a, kept if compatible (chi(s)^* sgn(s,a) sgn(s,d) = 1 for
// every s in S_a fixing d). The basis state is P|a,d>/||P|a,d>||, P = (1/N) sum_t chi(t)^* T_t, ||P|a,d>||^2 = |Stab(a,d)|/N.
// Matrix elements (gather form, target r' = (a', d')):
//   <r'|H|r> = sum over Fock states f with <a',d'|H|f> != 0 of <a',d'|H|f> sigma chi(t) sqrt(|Stab(r)|/|Stab(r')|),
// where T_t|f> = sigma |r>. Down hops keep a' (t in S_a'); up hops map the new up configuration back to its
// representative with t0 (tabulated per hop), then the down configuration follows (tabulated rank map ptab[t][rank]).
// Vectors are interleaved (re, im) doubles; dot() is Re<x|y>, which is all Lanczos needs for Hermitian H.
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/inner_product.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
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

constexpr int MAXL = 31, MAXB = 256, MAXT = 32, BLOCK = 256, MAXF = 8;

__constant__ double c_c0[MAXB], c_c1[MAXB], c_c2[MAXB], c_sre[MAXB], c_sim[MAXB];
__constant__ int c_bi[MAXB], c_bj[MAXB];
__constant__ uint32_t c_binom[MAXL + 1][MAXL + 1];

static uint32_t h_binom[MAXL + 1][MAXL + 1];
static int g_L = 0, g_model = 0, g_N = 0, g_group = 0;
static std::vector<int> g_bi, g_bj;
static std::vector<double> g_c0, g_c1, g_c2, g_sre, g_sim;
static std::vector<std::vector<int>> g_perm;                     // [t][i]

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

static uint32_t hperm(uint32_t c, int t, int &par) {            // image of c under t and the parity of the reordering
    uint32_t o = 0;
    int p = 0;
    const int *pm = g_perm[t].data();
    for (; c; c &= c - 1) {
        int q = pm[__builtin_ctz(c)];
        p += __builtin_popcount(o >> q);
        o |= 1u << q;
    }
    par = p & 1;
    return o;
}

static std::vector<uint32_t> configs(int L, int n) {
    std::vector<uint32_t> v;
    if (n < 0 || n > L) throw std::runtime_error("bad particle number");
    if (n == 0) return {0u};
    for (uint32_t c = (1u << n) - 1;;) {                        // Gosper: increasing order
        v.push_back(c);
        uint32_t t = c | (c - 1);
        uint64_t nx = (uint64_t)(t + 1) | (((~t & -~t) - 1) >> (__builtin_ctz(c) + 1));
        if (nx >= (1ull << L)) break;
        c = (uint32_t)nx;
    }
    return v;
}

template <class T> static T *dcopy(const std::vector<T> &h) {
    T *p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// ---------------------------------------------------------------- device vector
struct DVec {
    double *p = nullptr;
    size_t n = 0;
    explicit DVec(size_t n_) : n(n_) {
        CK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(double)));
        CK(cudaMemset(p, 0, std::max<size_t>(1, n) * sizeof(double)));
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

// ---------------------------------------------------------------- symmetric sector
struct SymSector {
    int nup, ndn, model, group;
    uint32_t Du = 0, Dd = 0;
    size_t D = 0;
    std::vector<std::complex<double>> chi;
    // host copies (inspection and tests)
    std::vector<uint32_t> cu, cd, reps, cls_rank;
    std::vector<int> rep_cls, stab_row, stab, cls_off;
    std::vector<uint8_t> cls_nstab, upt0;
    std::vector<int> uptab;                                      // every up rank: representative index; upt0 = t0 | par << 7
    std::vector<uint64_t> rep_off;
    std::vector<uint32_t> rep_dloc;
    int ncls = 0;
    // device
    uint32_t *d_cd = nullptr, *d_reps = nullptr, *d_dloc = nullptr, *d_clsrank = nullptr, *d_ptab = nullptr;
    uint64_t *d_off = nullptr;
    int *d_cls = nullptr, *d_stabrow = nullptr, *d_stab = nullptr, *d_clsoff = nullptr, *d_clslocal = nullptr;
    uint8_t *d_nstab = nullptr, *d_upt0 = nullptr;
    int *d_uptab = nullptr;
    double *d_chi = nullptr;                                     // (re[N], im[N])
    int *d_uhrow = nullptr, *d_uhsrc = nullptr, *d_uhcode = nullptr;   // up hops per target representative
    int *d_rd = nullptr, *d_sd = nullptr, *d_kd = nullptr;            // down hops: CSR over target down rank

    SymSector(int nup_, int ndn_, py::array_t<std::complex<double>> chi_)
        : nup(nup_), ndn(ndn_), model(g_model), group(g_group) {
        if (!g_L || !g_N) throw std::runtime_error("call set_model and set_group first");
        if ((int)chi_.size() != g_N) throw std::runtime_error("chi must have one entry per group element");
        chi.assign(chi_.data(), chi_.data() + g_N);
        for (int s = 0; s < g_N; ++s)                            // chi must be a character of the group
            for (int t = 0; t < g_N; ++t) {
                int u = compose(s, t);
                if (std::abs(chi[u] - chi[s] * chi[t]) > 1e-9) throw std::runtime_error("chi is not a character");
            }
        int L = g_L, N = g_N;
        cu = configs(L, nup);
        cd = configs(L, ndn);
        Du = (uint32_t)cu.size();
        Dd = (uint32_t)cd.size();
        // down rank maps under every translation: ptab[t * Dd + r] = rank(t d_r) | parity << 31
        std::vector<uint32_t> ptab((size_t)N * Dd);
        for (int t = 0; t < N; ++t)
            for (uint32_t r = 0; r < Dd; ++r) {
                int par;
                uint32_t img = hperm(cd[r], t, par);
                ptab[(size_t)t * Dd + r] = hrank(img) | ((uint32_t)par << 31);
            }
        // up representatives (smallest of the orbit) and their stabilizers
        std::vector<int> rep_of_rank(Du, -1);
        for (uint32_t r = 0; r < Du; ++r) {
            uint32_t c = cu[r];
            bool is_rep = true;
            int par;
            for (int t = 1; t < N && is_rep; ++t)
                if (hperm(c, t, par) < c) is_rep = false;
            if (is_rep) {
                rep_of_rank[r] = (int)reps.size();
                reps.push_back(c);
            }
        }
        size_t nrep = reps.size();
        uptab.resize(Du);
        upt0.resize(Du);
        for (uint32_t r = 0; r < Du; ++r) {
            uint32_t c = cu[r], best = c;
            int t0 = 0, p0 = 0;
            for (int t = 1; t < N; ++t) {
                int par;
                uint32_t img = hperm(c, t, par);
                if (img < best) { best = img; t0 = t; p0 = par; }
            }
            uptab[r] = rep_of_rank[hrank(best)];
            upt0[r] = (uint8_t)(t0 | p0 << 7);
        }
        std::map<std::vector<int>, int> cls_id;
        stab_row.assign(1, 0);
        rep_cls.resize(nrep);
        for (size_t a = 0; a < nrep; ++a) {
            std::vector<int> key;
            for (int t = 0; t < N; ++t) {
                int par;
                if (hperm(reps[a], t, par) == reps[a]) key.push_back(t | par << 8);
            }
            stab.insert(stab.end(), key.begin(), key.end());
            stab_row.push_back((int)stab.size());
            if (key.size() == 1) {
                rep_cls[a] = -1;
                continue;
            }
            auto it = cls_id.find(key);
            if (it == cls_id.end()) it = cls_id.emplace(key, (int)cls_id.size()).first;
            rep_cls[a] = it->second;
        }
        // classes: down configurations that are representatives under S and compatible with chi
        ncls = (int)cls_id.size();
        std::vector<int> cls_local((size_t)ncls * Dd, -1);
        std::vector<uint32_t> cls_cnt(ncls, 0);
        cls_off.assign(ncls + 1, 0);
        std::vector<std::vector<int>> keys(ncls);
        for (auto &kv : cls_id) keys[kv.second] = kv.first;
        for (int c = 0; c < ncls; ++c) {
            for (uint32_t r = 0; r < Dd; ++r) {
                bool is_rep = true;
                for (int e : keys[c])
                    if ((ptab[(size_t)(e & 0xff) * Dd + r] & 0x7fffffffu) < r) { is_rep = false; break; }
                if (!is_rep) continue;
                int ns = 0;
                bool ok = true;
                for (int e : keys[c]) {
                    int s = e & 0xff;
                    uint32_t v = ptab[(size_t)s * Dd + r];
                    if ((v & 0x7fffffffu) != r) continue;
                    ++ns;
                    double sg = (((e >> 8) ^ (v >> 31)) & 1) ? -1.0 : 1.0;
                    if (std::abs(std::conj(chi[s]) * sg - 1.0) > 1e-8) ok = false;
                }
                if (!ok) continue;
                cls_local[(size_t)c * Dd + r] = (int)cls_cnt[c]++;
                cls_rank.push_back(r);
                cls_nstab.push_back((uint8_t)ns);
            }
            cls_off[c + 1] = (int)cls_rank.size();
        }
        rep_off.resize(nrep);
        rep_dloc.resize(nrep);
        D = 0;
        for (size_t a = 0; a < nrep; ++a) {
            rep_off[a] = D;
            rep_dloc[a] = rep_cls[a] < 0 ? Dd : cls_cnt[rep_cls[a]];
            D += rep_dloc[a];
        }
        // up hops into each representative: source Fock configuration c = a with one bond hop, mapped back by t0
        std::vector<int> uhrow(1, 0), uhsrc, uhcode;
        for (size_t a = 0; a < nrep; ++a) {
            uint32_t ar = reps[a];
            for (size_t k = 0; k < g_bi.size(); ++k) {
                int i = g_bi[k], j = g_bj[k];
                if (!(((ar >> i) ^ (ar >> j)) & 1)) continue;
                uint32_t c = ar ^ (1u << i) ^ (1u << j);
                int lo = i < j ? i : j, hi = i < j ? j : i;
                uint32_t between = ((1u << hi) - 1) ^ ((1u << (lo + 1)) - 1);
                int dir = (c >> i) & 1;                         // 0: c^dag_i c_j, 1: c^dag_j c_i (acting on c)
                uint32_t best = c;
                int t0 = 0, p0 = 0;
                for (int t = 1; t < N; ++t) {
                    int par;
                    uint32_t img = hperm(c, t, par);
                    if (img < best) { best = img; t0 = t; p0 = par; }
                }
                int src = rep_of_rank[hrank(best)];
                if (src < 0) throw std::runtime_error("internal: representative not found");
                uhsrc.push_back(src);
                uhcode.push_back((__builtin_popcount(c & between) & 1) | ((int)k << 1) | (i << 9) | (j << 14) |
                                 (dir << 19) | (t0 << 20) | (p0 << 25));
            }
            uhrow.push_back((int)uhsrc.size());
        }
        // down hops: CSR over the target down rank (as ed2d_gpu.Spin)
        std::vector<int> cnt(Dd + 1, 0), tg, src, code;
        for (uint32_t s = 0; s < Dd; ++s) {
            uint32_t c = cd[s];
            for (size_t k = 0; k < g_bi.size(); ++k) {
                int i = g_bi[k], j = g_bj[k];
                if (((c >> i) ^ (c >> j)) & 1) {
                    int lo = i < j ? i : j, hi = i < j ? j : i;
                    uint32_t between = ((1u << hi) - 1) ^ ((1u << (lo + 1)) - 1);
                    tg.push_back(hrank(c ^ (1u << i) ^ (1u << j)));
                    src.push_back(s);
                    code.push_back((__builtin_popcount(c & between) & 1) | ((int)k << 1) | (i << 9) | (j << 14) |
                                   (((c >> i) & 1) << 19));
                }
            }
        }
        for (int t : tg) cnt[t + 1]++;
        for (uint32_t a = 0; a < Dd; ++a) cnt[a + 1] += cnt[a];
        std::vector<int> pos(cnt.begin(), cnt.end() - 1), s2(src.size()), c2(src.size());
        for (size_t e = 0; e < tg.size(); ++e) {
            int p = pos[tg[e]]++;
            s2[p] = src[e];
            c2[p] = code[e];
        }
        d_cd = dcopy(cd);
        d_reps = dcopy(reps);
        d_dloc = dcopy(rep_dloc);
        d_clsrank = dcopy(cls_rank);
        d_ptab = dcopy(ptab);
        d_off = dcopy(rep_off);
        d_cls = dcopy(rep_cls);
        d_stabrow = dcopy(stab_row);
        d_stab = dcopy(stab);
        d_clsoff = dcopy(cls_off);
        d_clslocal = dcopy(cls_local);
        d_nstab = dcopy(cls_nstab);
        d_uhrow = dcopy(uhrow);
        d_uhsrc = dcopy(uhsrc);
        d_uhcode = dcopy(uhcode);
        d_rd = dcopy(cnt);
        d_sd = dcopy(s2);
        d_kd = dcopy(c2);
        d_uptab = dcopy(uptab);
        d_upt0 = dcopy(upt0);
        std::vector<double> ch(2 * N);
        for (int t = 0; t < N; ++t) {
            ch[t] = chi[t].real();
            ch[N + t] = chi[t].imag();
        }
        d_chi = dcopy(ch);
    }
    ~SymSector() {
        for (void *p : {(void *)d_cd, (void *)d_reps, (void *)d_dloc, (void *)d_clsrank, (void *)d_ptab, (void *)d_off,
                        (void *)d_cls, (void *)d_stabrow, (void *)d_stab, (void *)d_clsoff, (void *)d_clslocal,
                        (void *)d_nstab, (void *)d_uhrow, (void *)d_uhsrc, (void *)d_uhcode, (void *)d_rd,
                        (void *)d_sd, (void *)d_kd, (void *)d_chi, (void *)d_uptab, (void *)d_upt0})
            cudaFree(p);
    }
    SymSector(const SymSector &) = delete;
    SymSector &operator=(const SymSector &) = delete;

    static int compose(int s, int t) {                           // index of T_s T_t (site map perm[s][perm[t][i]])
        for (int u = 0; u < g_N; ++u) {
            bool ok = true;
            for (int i = 0; i < g_L && ok; ++i) ok = g_perm[u][i] == g_perm[s][g_perm[t][i]];
            if (ok) return u;
        }
        throw std::runtime_error("group not closed");
    }
};

// ---------------------------------------------------------------- kernel
// One block covers part of one row (up representative a'). Shared: wU[4 nb] (up-hop weights by the down occupations of
// the bond), wD[nb] (down-hop weights by the row's up occupations), bond phase (re, im), chi (re, im).
struct SymArgs {
    const double2 *x;
    double2 *y;
    uint32_t nrep, Dd;
    const uint32_t *cd, *reps, *dloc, *clsrank, *ptab;
    const uint64_t *off;
    const int *cls, *stabrow, *stab, *clsoff, *clslocal;
    const uint8_t *nstab;
    const int *uhrow, *uhsrc, *uhcode, *rd, *sd, *kd;
    const double *chi;
    int nb, N;
    double U, shift;
};

// Reduce down rank r (already moved along with the up configuration) under the stabilizer of representative a:
// smallest image, the element s reaching it (parity of the down part in par, up part from the stabilizer table) and
// the number of stabilizer elements fixing the result. Returns the local index in the row of a, or -1.
__device__ __forceinline__ int reduce_gen(const int *cls, const int *stabrow, const int *stab, const uint32_t *ptab,
                                          const int *clslocal, uint32_t Dd, int a, uint32_t r, int &s_best, int &par,
                                          int &cnt) {
    uint32_t best = 0xffffffffu;
    for (int e = stabrow[a]; e < stabrow[a + 1]; ++e) {
        int se = stab[e], s = se & 0xff;
        uint32_t v = ptab[(size_t)s * Dd + r], img = v & 0x7fffffffu;
        if (img < best) {
            best = img;
            s_best = s;
            par = ((se >> 8) ^ (v >> 31)) & 1;
            cnt = 1;
        } else if (img == best)
            ++cnt;
    }
    return clslocal[(size_t)cls[a] * Dd + best];
}

__device__ __forceinline__ int reduce_dn(const SymArgs &A, int a, uint32_t r, int &s_best, int &par, int &cnt) {
    return reduce_gen(A.cls, A.stabrow, A.stab, A.ptab, A.clslocal, A.Dd, a, r, s_best, par, cnt);
}

__global__ void k_hmul_sym(SymArgs A) {
    extern __shared__ double sw[];
    int nb = A.nb;
    double *wU = sw, *wD = sw + 4 * nb, *pre = sw + 5 * nb, *pim = sw + 6 * nb, *cre = sw + 7 * nb,
           *cim = sw + 7 * nb + A.N;
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= A.nrep) return;                                      // uniform over the block
    uint32_t ua = A.reps[a];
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
    for (int t = threadIdx.x; t < 2 * A.N; t += blockDim.x) cre[t] = A.chi[t];   // cim = cre + N
    __syncthreads();
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= A.dloc[a]) return;
    int ca = A.cls[a];
    uint32_t r = ca < 0 ? b : A.clsrank[A.clsoff[ca] + b];       // down rank of the target
    uint32_t db = A.cd[r];
    double nt = ca < 0 ? 1.0 : (double)A.nstab[A.clsoff[ca] + b];
    size_t row = A.off[a];
    double d = A.U * __popc(ua & db) + A.shift;
    double2 xv = A.x[row + b];
    double ar = d * xv.x, ai = d * xv.y;
    // up hops: source |c, db>, c = a' with one hop; T_t0 c = representative src
    for (int e = A.uhrow[a]; e < A.uhrow[a + 1]; ++e) {
        int code = A.uhcode[e], k = (code >> 1) & 0xff;
        double w = wU[k << 2 | ((db >> ((code >> 9) & 31)) & 1) << 1 | ((db >> ((code >> 14) & 31)) & 1)];
        w = (code & 1) ? w : -w;
        double hr = w * pre[k], hi = w * ((code >> 19) & 1 ? -pim[k] : pim[k]);
        int t0 = (code >> 20) & 31, par = (code >> 25) & 1;
        int src = A.uhsrc[e];
        uint32_t v = A.ptab[(size_t)t0 * A.Dd + r], rt = v & 0x7fffffffu;
        par ^= v >> 31;
        double gr = cre[t0], gi = cim[t0], ratio;
        size_t idx;
        if (A.cls[src] < 0) {
            idx = A.off[src] + rt;
            ratio = rsqrt(nt);
        } else {
            int s, p2, cnt;
            int loc = reduce_dn(A, src, rt, s, p2, cnt);
            if (loc < 0) continue;
            idx = A.off[src] + loc;
            par ^= p2;
            double tr = gr * cre[s] - gi * cim[s];
            gi = gr * cim[s] + gi * cre[s];
            gr = tr;
            ratio = sqrt(cnt / nt);
        }
        if (par) ratio = -ratio;
        double pr = ratio * (hr * gr - hi * gi), pi_ = ratio * (hr * gi + hi * gr);
        double2 xs = A.x[idx];
        ar = fma(pr, xs.x, fma(-pi_, xs.y, ar));
        ai = fma(pr, xs.y, fma(pi_, xs.x, ai));
    }
    // down hops: source |a', d''>, reduced under S_a'
    for (int f = A.rd[r]; f < A.rd[r + 1]; ++f) {
        int code = A.kd[f], k = (code >> 1) & 0xff;
        double w = (code & 1) ? wD[k] : -wD[k];
        double hr = w * pre[k], hi = w * ((code >> 19) & 1 ? -pim[k] : pim[k]);
        uint32_t sr = A.sd[f];
        if (ca < 0) {
            double2 xs = A.x[row + sr];
            ar = fma(hr, xs.x, fma(-hi, xs.y, ar));
            ai = fma(hr, xs.y, fma(hi, xs.x, ai));
            continue;
        }
        int s, par, cnt;
        int loc = reduce_dn(A, a, sr, s, par, cnt);
        if (loc < 0) continue;
        double ratio = sqrt(cnt / nt);
        if (par) ratio = -ratio;
        double pr = ratio * (hr * cre[s] - hi * cim[s]), pi_ = ratio * (hr * cim[s] + hi * cre[s]);
        double2 xs = A.x[row + loc];
        ar = fma(pr, xs.x, fma(-pi_, xs.y, ar));
        ai = fma(pr, xs.y, fma(pi_, xs.x, ai));
    }
    A.y[row + b] = make_double2(ar, ai);
}

// ---------------------------------------------------------------- field operators
// Fock matrix element <u, d| o_j^(dag) |us, ds> of the seed operators of ed2d_gpu.apply_op, for the target (u, d):
// kinds 0-3 o_j = c_{j,spin} f(n_{m,s}) (f = 1, 2n-1, 1-n, n; s the other spin, or the same if same), kind 4 (spin up
// only) o_j = c_{j,dn} S^-_m. gsign = (-1)^{N_up} for down-spin operators.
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

__device__ __forceinline__ bool op_elem(uint32_t ut, uint32_t dt, int j, int m, int kind, int add, int spin, int same,
                                        double gsign, uint32_t &us, uint32_t &ds, double &amp) {
    if (kind == 4) return sf_pair(ut, dt, j, m, add, us, ds, amp);
    uint32_t J = 1u << j;
    if (spin == 0) {
        if ((int)((ut >> j) & 1) != add) return false;
        int n = same ? (ut >> m) & 1 : (dt >> m) & 1;
        double f = kind == 0 ? 1.0 : kind == 1 ? 2.0 * n - 1.0 : kind == 2 ? 1.0 - n : (double)n;
        if (f == 0.0) return false;
        amp = (__popc(ut & (J - 1)) & 1) ? -f : f;
        us = ut ^ J;
        ds = dt;
    } else {
        if ((int)((dt >> j) & 1) != add) return false;
        int n = same ? (dt >> m) & 1 : (ut >> m) & 1;
        double f = kind == 0 ? 1.0 : kind == 1 ? 2.0 * n - 1.0 : kind == 2 ? 1.0 - n : (double)n;
        if (f == 0.0) return false;
        amp = (__popc(dt & (J - 1)) & 1) ? -gsign * f : gsign * f;
        us = ut;
        ds = dt ^ J;
    }
    return true;
}

// Monomial on the sites j, m = nb[j], m2 = nb2[j] and m3 = nb3[j]: O_j = F_1 F_2 ... F_n, factor code
// type | spin << 2 | role << 3 with type 0 = c, 1 = c^dag, 2 = n and role 0 = j, 1 = m, 2 = m2, 3 = m3. Gather form: |f> = O_j^dag |t> = amp |f> (amp = +-1,
// the same as <t|O_j|f> for a monomial); Fock order all up modes, then all down modes.
__device__ __forceinline__ bool mono_elem(uint32_t ut, uint32_t dt, int j, int m, int m2, int m3, int nfac,
                                          const int *fac, uint32_t &us, uint32_t &ds, double &amp) {
    uint32_t u = ut, d = dt;
    int par = 0;
    for (int i = 0; i < nfac; ++i) {
        int f = fac[i], type = f & 3, spin = (f >> 2) & 1, role = (f >> 3) & 3, site = role == 0 ? j : role == 1 ? m : role == 2 ? m2 : m3;
        uint32_t B = 1u << site;
        int occ = ((spin ? d : u) >> site) & 1;
        if (type == 2) {
            if (!occ) return false;
            continue;
        }
        if ((type == 0) == (occ == 1)) return false;               // adjoint: c -> c^dag (needs empty), c^dag -> c
        par += spin ? __popc(u) + __popc(d & (B - 1)) : __popc(u & (B - 1));
        if (spin) d ^= B; else u ^= B;
    }
    us = u;
    ds = d;
    amp = (par & 1) ? -1.0 : 1.0;
    return true;
}

struct OpArgs {
    const double2 *x;
    double2 *y;
    const double2 *coef;
    const int *nbr;
    int L, kind, add, spin, same;
    double gsign;
    // target sector
    uint32_t t_nrep;
    const uint32_t *t_reps, *t_dloc, *t_clsrank, *t_cd;
    const uint64_t *t_off;
    const int *t_cls, *t_clsoff;
    const uint8_t *t_nstab;
    // source sector
    uint32_t s_Dd;
    const int *s_uptab;
    const uint8_t *s_upt0;
    const uint32_t *s_ptab;
    const uint64_t *s_off;
    const int *s_cls, *s_stabrow, *s_stab, *s_clslocal;
    const double *s_chi;
    int N;
    int nfac, fac[MAXF];                                          // kind 5: monomial factors (apply_mono)
    const int *nbr2;                                              // kind 5: third site m2 = nbr2[j] (role 2)
    const int *nbr3;                                              // kind 5: fourth site m3 = nbr3[j] (role 3)
};

// y_r' = <r'| sum_j coef_j o_j^(dag) |x> = sum_j coef_j <a',d'|o_j|f> sigma chi_src(t) sqrt(|Stab(r)|/|Stab(r')|) x_r,
// T_t|f> = sigma|r>. Exact when sum_j coef_j o_j maps the source momentum onto the target one (ed2d_sym.py checks).
__global__ void k_op_sym(OpArgs A) {
    uint32_t a = blockIdx.y + gridDim.y * blockIdx.z;
    if (a >= A.t_nrep) return;
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= A.t_dloc[a]) return;
    int ca = A.t_cls[a];
    uint32_t r = ca < 0 ? b : A.t_clsrank[A.t_clsoff[ca] + b];
    uint32_t ut = A.t_reps[a], dt = A.t_cd[r];
    double nt = ca < 0 ? 1.0 : (double)A.t_nstab[A.t_clsoff[ca] + b];
    double ar = 0.0, ai = 0.0;
    for (int j = 0; j < A.L; ++j) {
        double2 cj = A.coef[j];
        if (cj.x == 0.0 && cj.y == 0.0) continue;
        uint32_t us, ds;
        double amp;
        if (A.kind == 5 ? !mono_elem(ut, dt, j, A.nbr[j], A.nbr2[j], A.nbr3[j], A.nfac, A.fac, us, ds, amp)
                        : !op_elem(ut, dt, j, A.nbr[j], A.kind, A.add, A.spin, A.same, A.gsign, us, ds, amp))
            continue;
        uint32_t ur = drank(us);
        int al = A.s_uptab[ur], tp = A.s_upt0[ur], t0 = tp & 0x7f, par = tp >> 7;
        uint32_t v = A.s_ptab[(size_t)t0 * A.s_Dd + drank(ds)], rt = v & 0x7fffffffu;
        par ^= v >> 31;
        double gr = A.s_chi[t0], gi = A.s_chi[A.N + t0], ratio;
        size_t idx;
        if (A.s_cls[al] < 0) {
            idx = A.s_off[al] + rt;
            ratio = rsqrt(nt);
        } else {
            int s, p2, cnt;
            int loc = reduce_gen(A.s_cls, A.s_stabrow, A.s_stab, A.s_ptab, A.s_clslocal, A.s_Dd, al, rt, s, p2, cnt);
            if (loc < 0) continue;
            idx = A.s_off[al] + loc;
            par ^= p2;
            double cr = A.s_chi[s], ci = A.s_chi[A.N + s], tr = gr * cr - gi * ci;
            gi = gr * ci + gi * cr;
            gr = tr;
            ratio = sqrt(cnt / nt);
        }
        amp *= par ? -ratio : ratio;
        double zr = amp * (cj.x * gr - cj.y * gi), zi = amp * (cj.x * gi + cj.y * gr);
        double2 xs = A.x[idx];
        ar += zr * xs.x - zi * xs.y;
        ai += zr * xs.y + zi * xs.x;
    }
    A.y[A.t_off[a] + b] = make_double2(ar, ai);
}

// ---------------------------------------------------------------- host API
static void set_model(int L, py::array_t<int> bi, py::array_t<int> bj, py::array_t<double> c0, py::array_t<double> c1,
                      py::array_t<double> c2, py::array_t<double> sre, py::array_t<double> sim) {
    if (L < 1 || L > MAXL) throw std::runtime_error("L out of range");
    size_t nb = bi.size();
    if (nb > MAXB || bj.size() != nb || c0.size() != nb || c1.size() != nb || c2.size() != nb || sre.size() != nb ||
        sim.size() != nb)
        throw std::runtime_error("bad bond arrays");
    for (int n = 0; n <= MAXL; ++n)
        for (int k = 0; k <= MAXL; ++k) {
            double v = 1;
            for (int t = 0; t < k; ++t) v = v * (n - t) / (t + 1);
            h_binom[n][k] = k > n ? 0 : (uint32_t)std::llround(v);
        }
    g_bi.assign(bi.data(), bi.data() + nb);
    g_bj.assign(bj.data(), bj.data() + nb);
    g_c0.assign(c0.data(), c0.data() + nb);
    g_c1.assign(c1.data(), c1.data() + nb);
    g_c2.assign(c2.data(), c2.data() + nb);
    g_sre.assign(sre.data(), sre.data() + nb);
    g_sim.assign(sim.data(), sim.data() + nb);
    for (size_t k = 0; k < nb; ++k)
        if (g_bi[k] >= g_bj[k] || g_bi[k] < 0 || g_bj[k] >= L) throw std::runtime_error("bad bond (need 0 <= i < j < L)");
    CK(cudaMemcpyToSymbol(c_binom, h_binom, sizeof(h_binom)));
    CK(cudaMemcpyToSymbol(c_bi, g_bi.data(), nb * sizeof(int)));
    CK(cudaMemcpyToSymbol(c_bj, g_bj.data(), nb * sizeof(int)));
    CK(cudaMemcpyToSymbol(c_c0, g_c0.data(), nb * sizeof(double)));
    CK(cudaMemcpyToSymbol(c_c1, g_c1.data(), nb * sizeof(double)));
    CK(cudaMemcpyToSymbol(c_c2, g_c2.data(), nb * sizeof(double)));
    CK(cudaMemcpyToSymbol(c_sre, g_sre.data(), nb * sizeof(double)));
    CK(cudaMemcpyToSymbol(c_sim, g_sim.data(), nb * sizeof(double)));
    g_L = L;
    g_N = 0;                                                      // the group must be set again for this model
    ++g_model;
}

// perm (N, L): site maps of the translation group, perm[0] the identity. Checks closure and that every bond maps onto
// a bond with the same weights and amplitude (conjugated if the image is reversed).
static void set_group(py::array_t<int, py::array::c_style | py::array::forcecast> perm) {
    if (!g_L) throw std::runtime_error("call set_model first");
    if (perm.ndim() != 2 || perm.shape(1) != g_L || perm.shape(0) < 1 || perm.shape(0) > MAXT)
        throw std::runtime_error("perm must be (N, L) with N <= 32");
    int N = (int)perm.shape(0);
    std::vector<std::vector<int>> P(N, std::vector<int>(g_L));
    for (int t = 0; t < N; ++t) {
        std::vector<int> seen(g_L, 0);
        for (int i = 0; i < g_L; ++i) {
            int v = perm.data()[t * g_L + i];
            if (v < 0 || v >= g_L || seen[v]++) throw std::runtime_error("perm row is not a permutation");
            P[t][i] = v;
            if (t == 0 && v != i) throw std::runtime_error("perm[0] must be the identity");
        }
    }
    std::map<std::pair<int, int>, size_t> bond;
    for (size_t k = 0; k < g_bi.size(); ++k) bond[{g_bi[k], g_bj[k]}] = k;
    for (int t = 0; t < N; ++t)
        for (size_t k = 0; k < g_bi.size(); ++k) {
            int i = P[t][g_bi[k]], j = P[t][g_bj[k]];
            bool rev = i > j;
            auto it = bond.find({rev ? j : i, rev ? i : j});
            if (it == bond.end()) throw std::runtime_error("H is not invariant: bond image missing");
            size_t q = it->second;
            double sim = rev ? -g_sim[q] : g_sim[q];
            if (std::abs(g_c0[q] - g_c0[k]) + std::abs(g_c1[q] - g_c1[k]) + std::abs(g_c2[q] - g_c2[k]) +
                    std::abs(g_sre[q] - g_sre[k]) + std::abs(sim - g_sim[k]) > 1e-10)
                throw std::runtime_error("H is not invariant: bond image differs");
        }
    g_perm = P;
    g_N = N;
    for (int s = 0; s < N; ++s)                                  // closure
        for (int t = 0; t < N; ++t) SymSector::compose(s, t);
    ++g_group;
}

static void check_sector(const SymSector &s) {
    if (s.model != g_model || s.group != g_group) throw std::runtime_error("sector built for a different model/group");
}

static void hmul(const SymSector &s, const DVec &x, DVec &y, double U, double shift) {
    check_sector(s);
    if (x.n != 2 * s.D || y.n != 2 * s.D || x.p == y.p) throw std::runtime_error("hmul: bad vectors");
    if (s.D == 0) return;
    int nb = (int)g_bi.size();
    SymArgs A{(const double2 *)x.p, (double2 *)y.p, (uint32_t)s.reps.size(), s.Dd, s.d_cd, s.d_reps, s.d_dloc,
              s.d_clsrank, s.d_ptab, s.d_off, s.d_cls, s.d_stabrow, s.d_stab, s.d_clsoff, s.d_clslocal, s.d_nstab,
              s.d_uhrow, s.d_uhsrc, s.d_uhcode, s.d_rd, s.d_sd, s.d_kd, s.d_chi, nb, g_N, U, shift};
    size_t shm = (7 * nb + 2 * g_N) * sizeof(double);
    uint32_t nrep = A.nrep, gy = nrep < 65535 ? nrep : 65535;
    dim3 grid((s.Dd + BLOCK - 1) / BLOCK, gy, (nrep + gy - 1) / gy);
    k_hmul_sym<<<grid, BLOCK, shm>>>(A);
    CK(cudaGetLastError());
}

static void apply_op(const SymSector &src, const SymSector &tgt, const DVec &x, DVec &y,
                     py::array_t<std::complex<double>> coef, int kind, bool add, int spin, py::object nb, bool same) {
    check_sector(src);
    check_sector(tgt);
    int dn = add ? 1 : -1;
    if (spin != 0 && spin != 1) throw std::runtime_error("apply_op: spin must be 0 (up) or 1 (down)");
    if (spin == 0 ? (tgt.ndn != src.ndn || tgt.nup != src.nup + dn) : (tgt.nup != src.nup || tgt.ndn != src.ndn + dn))
        throw std::runtime_error("apply_op: sectors");
    if (x.n != 2 * src.D || y.n != 2 * tgt.D || (int)coef.size() != g_L || kind < 0 || kind > 4)
        throw std::runtime_error("apply_op: bad arguments");
    if (kind == 4 && spin != 0) throw std::runtime_error("apply_op: spin-flip field (kind 4) is spin up only");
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
    if (tgt.D == 0) return;
    std::vector<double> h(2 * g_L);
    for (int j = 0; j < g_L; ++j) {
        h[2 * j] = coef.data()[j].real();
        h[2 * j + 1] = coef.data()[j].imag();
    }
    int *d_nb = dcopy(hnb);
    double *d_coef = dcopy(h);
    OpArgs A{(const double2 *)x.p, (double2 *)y.p, (const double2 *)d_coef, d_nb, g_L, kind, add ? 1 : 0, spin,
             same ? 1 : 0, (src.nup & 1) ? -1.0 : 1.0,
             (uint32_t)tgt.reps.size(), tgt.d_reps, tgt.d_dloc, tgt.d_clsrank, tgt.d_cd, tgt.d_off, tgt.d_cls,
             tgt.d_clsoff, tgt.d_nstab,
             src.Dd, src.d_uptab, src.d_upt0, src.d_ptab, src.d_off, src.d_cls, src.d_stabrow, src.d_stab,
             src.d_clslocal, src.d_chi, g_N};
    uint32_t nrep = A.t_nrep, gy = nrep < 65535 ? nrep : 65535;
    dim3 grid((tgt.Dd + BLOCK - 1) / BLOCK, gy, (nrep + gy - 1) / gy);
    k_op_sym<<<grid, BLOCK>>>(A);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    cudaFree(d_coef);
    cudaFree(d_nb);
}

// y = sum_j coef_j O_j x for a monomial O_j on the sites j, nb[j], nb2[j], nb3[j] (factor codes of mono_elem, F_1
// first = leftmost).
static void apply_mono(const SymSector &src, const SymSector &tgt, const DVec &x, DVec &y,
                       py::array_t<std::complex<double>> coef, std::vector<int> fac, py::object nb, py::object nb2,
                       py::object nb3) {
    check_sector(src);
    check_sector(tgt);
    if (fac.empty() || fac.size() > (size_t)MAXF) throw std::runtime_error("apply_mono: 1 to 8 factors");
    int dup = 0, ddn = 0;
    bool usem = false, usem2 = false, usem3 = false;
    for (int f : fac) {
        if (f < 0 || f > 31 || (f & 3) == 3) throw std::runtime_error("apply_mono: bad factor code");
        int dlt = (f & 3) == 0 ? -1 : (f & 3) == 1 ? 1 : 0;
        ((f >> 2) & 1 ? ddn : dup) += dlt;
        usem |= ((f >> 3) & 3) == 1;
        usem2 |= ((f >> 3) & 3) == 2;
        usem3 |= ((f >> 3) & 3) == 3;
    }
    if (tgt.nup != src.nup + dup || tgt.ndn != src.ndn + ddn) throw std::runtime_error("apply_mono: sectors");
    if (x.n != 2 * src.D || y.n != 2 * tgt.D || (int)coef.size() != g_L) throw std::runtime_error("apply_mono: bad arguments");
    std::vector<int> hnb(g_L);
    for (int j = 0; j < g_L; ++j) hnb[j] = j;
    if (usem) {
        if (nb.is_none()) throw std::runtime_error("apply_mono: factors on m need nb");
        auto a = nb.cast<py::array_t<int, py::array::c_style | py::array::forcecast>>();
        if ((int)a.size() != g_L) throw std::runtime_error("apply_mono: nb must have length L");
        for (int j = 0; j < g_L; ++j) {
            hnb[j] = a.data()[j];
            if (hnb[j] < 0 || hnb[j] >= g_L || hnb[j] == j) throw std::runtime_error("apply_mono: need 0 <= nb[j] < L, nb[j] != j");
        }
    }
    std::vector<int> hnb2(g_L);
    for (int j = 0; j < g_L; ++j) hnb2[j] = j;
    if (usem2) {
        if (nb2.is_none()) throw std::runtime_error("apply_mono: factors on m2 need nb2");
        auto a = nb2.cast<py::array_t<int, py::array::c_style | py::array::forcecast>>();
        if ((int)a.size() != g_L) throw std::runtime_error("apply_mono: nb2 must have length L");
        for (int j = 0; j < g_L; ++j) {
            hnb2[j] = a.data()[j];
            if (hnb2[j] < 0 || hnb2[j] >= g_L || hnb2[j] == j || (usem && hnb2[j] == hnb[j]))
                throw std::runtime_error("apply_mono: need 0 <= nb2[j] < L, nb2[j] != j, nb2[j] != nb[j]");
        }
    }
    std::vector<int> hnb3(g_L);
    for (int j = 0; j < g_L; ++j) hnb3[j] = j;
    if (usem3) {
        if (nb3.is_none()) throw std::runtime_error("apply_mono: factors on m3 need nb3");
        auto a = nb3.cast<py::array_t<int, py::array::c_style | py::array::forcecast>>();
        if ((int)a.size() != g_L) throw std::runtime_error("apply_mono: nb3 must have length L");
        for (int j = 0; j < g_L; ++j) {
            hnb3[j] = a.data()[j];
            if (hnb3[j] < 0 || hnb3[j] >= g_L || hnb3[j] == j || (usem && hnb3[j] == hnb[j]) ||
                (usem2 && hnb3[j] == hnb2[j]))
                throw std::runtime_error("apply_mono: need 0 <= nb3[j] < L, nb3[j] != j, nb[j], nb2[j]");
        }
    }
    if (tgt.D == 0) return;
    std::vector<double> h(2 * g_L);
    for (int j = 0; j < g_L; ++j) {
        h[2 * j] = coef.data()[j].real();
        h[2 * j + 1] = coef.data()[j].imag();
    }
    int *d_nb = dcopy(hnb), *d_nb2 = dcopy(hnb2), *d_nb3 = dcopy(hnb3);
    double *d_coef = dcopy(h);
    OpArgs A{(const double2 *)x.p, (double2 *)y.p, (const double2 *)d_coef, d_nb, g_L, 5, 0, 0, 0, 1.0,
             (uint32_t)tgt.reps.size(), tgt.d_reps, tgt.d_dloc, tgt.d_clsrank, tgt.d_cd, tgt.d_off, tgt.d_cls,
             tgt.d_clsoff, tgt.d_nstab,
             src.Dd, src.d_uptab, src.d_upt0, src.d_ptab, src.d_off, src.d_cls, src.d_stabrow, src.d_stab,
             src.d_clslocal, src.d_chi, g_N};
    A.nfac = (int)fac.size();
    for (size_t i = 0; i < fac.size(); ++i) A.fac[i] = fac[i];
    A.nbr2 = d_nb2;
    A.nbr3 = d_nb3;
    uint32_t nrep = A.t_nrep, gy = nrep < 65535 ? nrep : 65535;
    dim3 grid((tgt.Dd + BLOCK - 1) / BLOCK, gy, (nrep + gy - 1) / gy);
    k_op_sym<<<grid, BLOCK>>>(A);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    cudaFree(d_coef);
    cudaFree(d_nb);
    cudaFree(d_nb2);
    cudaFree(d_nb3);
}

PYBIND11_MODULE(ed2d_sym, m) {
    m.doc() = "Momentum-sector GPU ED primitives (translation group) for generalized Hubbard clusters";
    m.def("set_model", &set_model, py::arg("L"), py::arg("bi"), py::arg("bj"), py::arg("c0"), py::arg("c1"),
          py::arg("c2"), py::arg("sre"), py::arg("sim"));
    m.def("set_group", &set_group, py::arg("perm"));
    m.def("mem_info", []() {
        size_t f, t;
        CK(cudaMemGetInfo(&f, &t));
        return py::make_tuple(f, t);
    });
    m.def("synchronize", []() { CK(cudaDeviceSynchronize()); });

    py::class_<DVec>(m, "DVec", py::module_local())
        .def(py::init<size_t>())
        .def_readonly("n", &DVec::n)
        .def("random", [](DVec &v, uint64_t seed) {
            k_random<<<nblk(v.n), BLOCK>>>(v.p, v.n, seed);
            CK(cudaGetLastError());
        })
        .def("zero", [](DVec &v) { CK(cudaMemset(v.p, 0, v.n * sizeof(double))); })
        .def("to_numpy", [](const DVec &v) {
            py::array_t<double> a(std::vector<py::ssize_t>{(py::ssize_t)v.n}, std::vector<py::ssize_t>{(py::ssize_t)sizeof(double)});
            CK(cudaMemcpy(a.mutable_data(), v.p, v.n * sizeof(double), cudaMemcpyDeviceToHost));
            return a;
        })
        .def("from_numpy", [](DVec &v, py::array_t<double, py::array::c_style | py::array::forcecast> a) {
            if ((size_t)a.size() != v.n) throw std::runtime_error("from_numpy: size mismatch");
            CK(cudaMemcpy(v.p, a.data(), v.n * sizeof(double), cudaMemcpyHostToDevice));
        });

    py::class_<SymSector>(m, "SymSector", py::module_local())
        .def(py::init<int, int, py::array_t<std::complex<double>>>(), py::arg("nup"), py::arg("ndn"), py::arg("chi"))
        .def_readonly("nup", &SymSector::nup)
        .def_readonly("ndn", &SymSector::ndn)
        .def_readonly("dim", &SymSector::D)
        .def_readonly("Du", &SymSector::Du)
        .def_readonly("Dd", &SymSector::Dd)
        .def_readonly("ncls", &SymSector::ncls)
        .def_property_readonly("nrep", [](const SymSector &s) { return s.reps.size(); })
        .def_property_readonly("reps", [](const SymSector &s) { return py::array_t<uint32_t>(s.reps.size(), s.reps.data()); })
        .def_property_readonly("conf_dn", [](const SymSector &s) { return py::array_t<uint32_t>(s.cd.size(), s.cd.data()); })
        .def("basis", [](const SymSector &s) {
            // (up representative, down configuration, |Stab(a, d)|) of every basis state, in storage order
            std::vector<uint32_t> u, d, ns;
            u.reserve(s.D);
            d.reserve(s.D);
            ns.reserve(s.D);
            for (size_t a = 0; a < s.reps.size(); ++a)
                for (uint32_t b = 0; b < s.rep_dloc[a]; ++b) {
                    int c = s.rep_cls[a];
                    u.push_back(s.reps[a]);
                    d.push_back(s.cd[c < 0 ? b : s.cls_rank[s.cls_off[c] + b]]);
                    ns.push_back(c < 0 ? 1 : s.cls_nstab[s.cls_off[c] + b]);
                }
            return py::make_tuple(py::array_t<uint32_t>(u.size(), u.data()), py::array_t<uint32_t>(d.size(), d.data()),
                                  py::array_t<uint32_t>(ns.size(), ns.data()));
        });

    m.def("dot", &dot);
    m.def("axpy", &axpy, "y += a x", py::arg("y"), py::arg("a"), py::arg("x"));
    m.def("scale", &scale);
    m.def("copy", &copy, "y = x", py::arg("y"), py::arg("x"));
    m.def("scalar_doubles", []() { return 2; }, "doubles per basis state (always complex)");
    m.def("apply_op", &apply_op,
          "y = sum_j coef_j o_{j,spin}(^dag) x between momentum sectors (same operators as ed2d_gpu.apply_op); coef must "
          "map the source momentum onto the target one",
          py::arg("src"), py::arg("tgt"), py::arg("x"), py::arg("y"), py::arg("coef"), py::arg("kind"), py::arg("add"),
          py::arg("spin") = 0, py::arg("nb") = py::none(), py::arg("same") = false);
    m.def("apply_mono", &apply_mono,
          "y = sum_j coef_j O_j x, O_j = F_1 ... F_n a monomial on the sites j, nb[j], nb2[j], nb3[j] (factor code "
          "type | spin << 2 | role << 3; type 0 = c, 1 = c^dag, 2 = n; role 0 = j, 1 = nb[j], 2 = nb2[j], "
          "3 = nb3[j]); coef must map the source momentum onto the target one",
          py::arg("src"), py::arg("tgt"), py::arg("x"), py::arg("y"), py::arg("coef"), py::arg("fac"),
          py::arg("nb") = py::none(), py::arg("nb2") = py::none(), py::arg("nb3") = py::none());
    m.def("hmul", &hmul, "y = (H + shift) x in the momentum sector", py::arg("sector"), py::arg("x"), py::arg("y"),
          py::arg("U"), py::arg("shift") = 0.0);
}
