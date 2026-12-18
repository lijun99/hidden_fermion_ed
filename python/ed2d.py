"""Fermi-level c/q composition on 2D clusters of the generalized Hubbard model, matrix-free on the GPU.

H = -sum_<ij>,s (c^dag_is c_js + h.c.)[t_AA (1-n_i)(1-n_j) + t_AB (n_i(1-n_j) + n_j(1-n_i)) + t_BB n_i n_j] + U sum n_up n_dn,
n = n_sbar. Clusters are tori spanned by integer superlattice vectors L1, L2 of the square lattice, with boundary
signs bc = (bc1, bc2) or a general twist (theta1, theta2); a 1D chain is L2 = (0, 1).

For each k the spin-up seeds o_k^(dag)|0>, o = c, q, e, d, are fed to a Lanczos continued fraction (cuda_ed/ed2d_gpu).
With real H and |0> the cos(k.r) and sin(k.r) seeds are run separately and Z_o(k) = Z_o^cos + Z_o^sin (exact for the
diagonal residues); a complex twist uses the plane-wave seed directly. C = (Z_c - Z_q)/(Z_c + Z_q) and
rho = sgn(C) sqrt(Z_d/Z_e) of the pole nearest the Fermi level.

ED2D_GPU_DIR overrides the folder that holds the compiled ed2d_gpu module (default: cuda_ed/ in the repository root).
  python python/ed2d.py test
  python python/ed2d.py run --L1 4 0 --L2 0 4 --nsig 5 --U 8 [--tAB 1 --tBB 1] [--bc 1 1 | --twist 0.25 0.5] [--m 200]
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal

sys.path.insert(0, os.environ.get('ED2D_GPU_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cuda_ed')))
KINDS = {'c': 0, 'q': 1, 'e': 2, 'd': 3}
NB4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
# Fields o_j = sum_terms w c_j f_kind(n_{m,s}): term (w, kind, delta, same) with m = j + delta (None: m = j) and s the other
# spin, or the same spin if same. Names joined by '+' are sums (polarisation seeds), e.g. 'e+xo'.
FIELDS = {'c': ((1.0, 0, None, False),), 'q': ((1.0, 1, None, False),), 'e': ((1.0, 2, None, False),),
          'd': ((1.0, 3, None, False),),
          'xo': tuple((0.25, 1, dl, False) for dl in NB4),          # c_j <2 n_{j+delta, sbar} - 1>_delta (neighbour q-type)
          'xs': tuple((0.25, 1, dl, True) for dl in NB4),           # c_j <2 n_{j+delta, s} - 1>_delta (same-spin neighbour)
          'sf': tuple((0.25, 4, dl, False) for dl in NB4),
          'di': ((1j, 3, None, False),)}                           # i d: seed e+di gives G_ed - G_de (complex mode)          # <c_{j,dn} S^-_{j+delta}>_delta (spin-flip; spin up only)
# kind 4 (spin flip): with xs - xo = 4 c_up S^z, span{xo, xs, sf} contains the spin-polaron singlet c_up S^z + c_dn S^-.


def field_terms(name):
    return tuple(t for part in name.split('+') for t in FIELDS[part])


def nbmap(cl, dl):
    return np.array([cl.reduce(r + np.array(dl))[0] for r in cl.sites], dtype=np.int32)


def cluster_offsets(cl):
    """Offsets d = r - r_0 (r != r_0) to every other site of the cluster, one representative each."""
    return [tuple(int(x) for x in r - cl.sites[0]) for r in cl.sites[1:]]


def register_pfield(cl, tag, p, pts=None):
    """Momentum-resolved composites over all offsets d != 0 of the cluster, weight w(d) = average of cos(p'.d) over the
    point-group star of p (p in units of pi; s-wave projection). Adds FIELDS entries
      Sz<tag> = c_{j,up} sum_d w(d) S^z_{j+d},  Sf<tag> = sum_d w(d) S^-_{j+d} c_{j,dn}  (kind 4, spin up only),
      R<tag>  = c_{j,up} sum_d w(d) (n_{j+d} - 1).
    For p = Q = (1, 1) these are the electron dressed by the staggered spin / charge, c_{k-Q} S^z_Q etc. p must be a
    momentum of the periodic cluster (density fluctuations carry no twist), so that w does not depend on the representative.
    pts: explicit list of momenta (units of pi) to average over instead of the star of p, for clusters without the full
    point group or without p itself (e.g. sheared 16: Q is absent, (+-3/4, 1) pi are its nearest momenta)."""
    if pts is None:
        p = np.pi * np.asarray(p, dtype=float)
        star = {(sx * a, sy * b) for a, b in ((p[0], p[1]), (p[1], p[0])) for sx in (1, -1) for sy in (1, -1)}
    else:
        star = {tuple(np.pi * np.asarray(q, dtype=float)) for q in pts}
        p = np.pi * np.asarray(pts[0], dtype=float)
    for q in star:
        assert np.allclose(np.cos(np.array(q) @ cl.A), 1.0), f'p = {p / np.pi} pi is not a periodic cluster momentum'
    Sz, Sf, R = [], [], []
    for d in cluster_offsets(cl):
        w = float(np.mean([np.cos(np.dot(q, d)) for q in star]))
        if abs(w) < 1e-12:
            continue
        Sz += [(w / 4, 1, d, True), (-w / 4, 1, d, False)]          # S^z_m = [(2n_{m,up}-1) - (2n_{m,dn}-1)]/4
        Sf += [(w, 4, d, False)]
        R += [(w / 2, 1, d, True), (w / 2, 1, d, False)]            # n_m - 1 = [(2n_{m,up}-1) + (2n_{m,dn}-1)]/2
    FIELDS['Sz' + tag], FIELDS['Sf' + tag], FIELDS['R' + tag] = tuple(Sz), tuple(Sf), tuple(R)


# ---------------------------------------------------------------- geometry
class Cluster:
    """Torus with psi(r + A n) = e^{i theta.n} psi(r); theta = pi (1 - bc)/2, or an explicit twist (radians).

    bonds: (i, j, s) with i < j and amplitude s for c^dag_i c_j (the bond term is -w (s c^dag_i c_j + h.c.)).
    tp: next-nearest-neighbour bonds (1, +-1) with s scaled by tp, i.e. t'_AA = tp tAA, t'_AB = tp tAB, t'_BB = tp tBB
      (plain t' = tp for Hubbard; cuprate hole doping: tp ~ -0.3).
    pattern: optional bond-current pattern, extra phase e^{i beta f(x)} on the y bond c^dag_r c_{r+y} (zero net flux):
      'pte' f = (-1)^x                  PT-even about a site (flux stripes of opposite sign map onto each other)
      'pts' f = sin(pi x/2)             P-even about x = 0 but PT-even about x = 1 (shifted-centre control)
      'ptb' f = (0, 1, 2, 0)[x mod 4]   no inversion centre: PT broken (y-bond profile f(c - x) != f(x) for all c)
    For a y-bond profile f(x), inversion about x0 combined with K is a symmetry iff f(2 x0 - x) = f(x).
    Need L1_x, L2_x divisible by 4 (2 for pte). eps, shells and momenta are those of the unpatterned cluster.
    """
    PATTERNS = {'pte': lambda x: (-1.0) ** x, 'pts': lambda x: np.sin(np.pi * x / 2),
                'ptb': lambda x: (0.0, 1.0, 2.0, 0.0)[int(x) % 4]}

    def __init__(self, L1, L2, bc=(1, 1), deltas=((1, 0), (0, 1)), twist=None, pattern=None, beta=0.0, tp=0.0):
        self.A = np.array([L1, L2], dtype=int).T                   # columns are the superlattice vectors
        self.N = int(round(abs(np.linalg.det(self.A))))
        self.bc = tuple(bc)
        self.theta = (np.pi * (1 - np.array(bc, dtype=float)) / 2 if twist is None
                      else np.asarray(twist, dtype=float))
        self.twisted = twist is not None
        Ainv = np.linalg.inv(self.A)
        span = np.abs(self.A).sum(axis=1)
        cand = [(x, y) for x in range(-span[0], span[0] + 1) for y in range(-span[1], span[1] + 1)]
        self.sites = np.array([r for r in cand if np.all((f := Ainv @ r) > -1e-9) and np.all(f < 1 - 1e-9)])
        assert len(self.sites) == self.N, (len(self.sites), self.N)
        self.index = {tuple(r): i for i, r in enumerate(self.sites)}
        self.pattern, self.beta, self.tp = pattern, float(beta), float(tp)
        wdl = {tuple(dl): 1.0 for dl in deltas}                   # t': diagonal bonds with all channels scaled by tp
        if self.tp != 0.0:
            wdl.update({(1, 1): self.tp, (1, -1): self.tp})
        if pattern is not None:
            per = 2 if pattern == 'pte' else 4
            assert self.A[0, 0] % per == 0 and self.A[0, 1] % per == 0, 'pattern incompatible with the cluster'

        def make_bonds(pat):
            bonds = {}
            for i, r in enumerate(self.sites):
                for dl, wt in wdl.items():
                    j, wind = self.reduce(r + np.array(dl))
                    if j == i:
                        continue
                    s = wt * np.exp(1j * self.theta @ wind)       # amplitude of c^dag_i c_j
                    if pat and tuple(dl) == (0, 1):
                        s = s * np.exp(1j * self.beta * self.PATTERNS[pattern](r[0]))
                    key = (min(i, j), max(i, j))
                    bonds[key] = bonds.get(key, 0) + (s if i < j else np.conj(s))
            return [(i, j, s) for (i, j), s in sorted(bonds.items()) if abs(s) > 1e-12]

        self.bonds = make_bonds(pattern is not None and self.beta != 0.0)
        self.cplx = any(abs(np.imag(s)) > 1e-12 for _, _, s in self.bonds)
        if not self.cplx:
            self.bonds = [(i, j, float(np.round(np.real(s), 12))) for i, j, s in self.bonds]
        bonds0 = make_bonds(False)
        phi = self.theta / (2 * np.pi)
        B = 2 * np.pi * Ainv.T                                    # k . L_a = 2 pi (m_a + phi_a)
        ks = {}
        for m1 in range(-self.N, self.N + 1):
            for m2 in range(-self.N, self.N + 1):
                k = B @ (np.array([m1, m2]) + phi)
                key = tuple(np.round(np.mod(k + 1e-9, 2 * np.pi) - 1e-9, 9))
                ks.setdefault(key, np.mod(k + 1e-9, 2 * np.pi) - 1e-9)
        self.ks = np.array(sorted(ks.values(), key=lambda k: (round(k[0], 6), round(k[1], 6))))
        assert len(self.ks) == self.N, (len(self.ks), self.N)
        h = np.zeros((self.N, self.N), dtype=complex)
        for i, j, s in bonds0:
            h[i, j] -= s
            h[j, i] -= np.conj(s)
        P = np.exp(1j * self.ks @ self.sites.T) / np.sqrt(self.N)  # (k, r)
        self.eps = np.real(np.einsum('kr,rs,ks->k', P.conj(), h, P))
        assert np.allclose(h @ P.T, P.T * self.eps), 'plane waves are not eigenvectors (bc inconsistent?)'

    def reduce(self, r):
        n = np.floor(np.linalg.inv(self.A) @ r + 1e-9).astype(int)
        return self.index[tuple(r - self.A @ n)], n

    def shells(self, nsig):
        """Removal and addition momenta at U = 0 for nsig electrons per spin; closed if a gap separates them."""
        o = np.argsort(self.eps, kind='stable')
        e = self.eps[o]
        top, bot = e[nsig - 1], e[nsig] if nsig < self.N else np.inf
        m = [int(i) for i in o if abs(self.eps[i] - top) < 1e-9]
        p = [int(i) for i in o if abs(self.eps[i] - bot) < 1e-9]
        return m, p, bot - top > 1e-9

    def coeffs(self, tAA, tAB, tBB):
        """Arguments of ed2d_gpu.set_model after L: real mode folds the bond factor into c0..c2."""
        bi = np.array([b[0] for b in self.bonds], dtype=np.int32)
        bj = np.array([b[1] for b in self.bonds], dtype=np.int32)
        s = np.array([b[2] for b in self.bonds], dtype=complex)
        c = (tAA, tAB - tAA, tAA - 2 * tAB + tBB)
        if not self.cplx:
            return (bi, bj, *(s.real * ci for ci in c))
        one = np.ones(len(bi))
        return (bi, bj, *(one * ci for ci in c), s.real.copy(), s.imag.copy())

    def name(self):
        L1, L2 = self.A.T
        tag = (f'tw{self.theta[0] / np.pi:.4f}_{self.theta[1] / np.pi:.4f}' if self.twisted
               else f'bc{self.bc[0]:+d}{self.bc[1]:+d}')
        if self.tp != 0.0:
            tag += f'_tp{self.tp:g}'
        if self.pattern is not None:
            tag += f'_{self.pattern}{self.beta:g}'
        return f'L1_{L1[0]}_{L1[1]}_L2_{L2[0]}_{L2[1]}_{tag}'.replace('-', 'm')


# ---------------------------------------------------------------- GPU Lanczos
def _G():
    import ed2d_gpu
    return ed2d_gpu


def lanczos_gs(sec, U, want=True, maxit=1500, tol=1e-10, seed=7, check=10):
    G = _G()
    D = sec.dim * G.scalar_doubles()                             # complex vectors: interleaved (re, im)
    v, vp, w = G.DVec(D), G.DVec(D), G.DVec(D)

    def start(x):
        x.random(seed)
        G.scale(x, 1 / np.sqrt(G.dot(x, x)))

    start(v)
    al, be = [], []
    E = np.inf
    for it in range(maxit):
        G.hmul(sec, v, w, U)
        if it:
            G.axpy(w, -be[-1], vp)
        a = G.dot(w, v)
        G.axpy(w, -a, v)
        al.append(a)
        b = np.sqrt(max(G.dot(w, w), 0.0))
        if (it + 1) % check == 0 or b < 1e-12:
            ev, S = eigh_tridiagonal(np.array(al), np.array(be))
            res = b * abs(S[-1, 0])
            if res < tol * max(1, abs(ev[0])) or b < 1e-12:
                E = ev[0]
                break
        be.append(b)
        vp, v, w = v, w, vp
        G.scale(v, 1 / b)
    else:
        raise RuntimeError(f'Lanczos not converged: res {res:.2e}')
    gap = ev[1] - ev[0] if len(ev) > 1 else np.nan
    info = dict(iters=len(al), ritz_gap=gap)
    if not want:
        return E, None, info
    s = S[:, 0]
    psi = G.DVec(D)
    start(v)
    vp.zero()
    for j in range(len(al)):
        G.axpy(psi, s[j], v)
        if j == len(al) - 1:
            break
        G.hmul(sec, v, w, U)
        if j:
            G.axpy(w, -be[j - 1], vp)
        G.axpy(w, -al[j], v)
        G.scale(w, 1 / be[j])
        vp, v, w = v, w, vp
    G.scale(psi, 1 / np.sqrt(G.dot(psi, psi)))
    G.hmul(sec, psi, w, U)
    E = G.dot(psi, w)
    G.axpy(w, -E, psi)
    info['resid'] = np.sqrt(G.dot(w, w))
    del v, vp, w
    return E, psi, info


def green(src, tgt, psi, coef, kind, add, U, m=200, cl=None, spin=0):
    """Poles (absolute energies of tgt) and weights of <psi| o (z - H)^-1 o^dag |psi> for the seed sum_j coef_j o_j^dag.

    kind: a FIELDS name or a '+'-sum of names (neighbour-dressed fields need the cluster cl for the neighbour maps)."""
    G = _G()
    n = tgt.dim * G.scalar_doubles()
    v = G.DVec(n)
    coef = np.ascontiguousarray(coef, dtype=complex)
    terms = field_terms(kind)
    if len(terms) == 1 and terms[0][2] is None and terms[0][0] == 1.0:
        G.apply_op(src, tgt, psi, v, coef, terms[0][1], add, spin)
    else:
        v.zero()
        tmp = G.DVec(n)
        for w, k, dl, same in terms:                              # weight folded into coef (complex weights allowed)
            G.apply_op(src, tgt, psi, tmp, coef * w, k, add, spin, None if dl is None else nbmap(cl, dl), same)
            G.axpy(v, 1.0, tmp)
        del tmp
    return cfrac(tgt, v, U, m)


def cfrac(sec, v, U, m=200):
    """Poles and weights of <v| (z - H)^-1 |v> in sector sec (Lanczos continued fraction); v is overwritten."""
    G = _G()
    tgt = sec
    n2 = G.dot(v, v)
    if n2 < 1e-26:
        return np.zeros(0), np.zeros(0)
    G.scale(v, 1 / np.sqrt(n2))
    vp, w = G.DVec(v.n), G.DVec(v.n)
    al, be = [], []
    for it in range(m):
        G.hmul(tgt, v, w, U)
        if it:
            G.axpy(w, -be[-1], vp)
        a = G.dot(w, v)
        G.axpy(w, -a, v)
        al.append(a)
        b = np.sqrt(max(G.dot(w, w), 0.0))
        if b < 1e-10 or it == m - 1:
            break
        be.append(b)
        vp, v, w = v, w, vp
        G.scale(v, 1 / b)
    ev, S = eigh_tridiagonal(np.array(al), np.array(be))
    return ev, n2 * S[0] ** 2


def equal_time(cl, s0, s1, psi):
    """Equal-time correlations of |psi> (sector s0 = (N_up, N_dn)) from norms and overlaps of removal states in
    s1 = (N_up - 1, N_dn), for every offset d_k = sites[k] - sites[0] (k >= 1), averaged over the origin j:
      corr_same[k] = <n_{j,up} n_{j+d,up}>,  corr_opp[k] = <n_{j,up} n_{j+d,dn}>,  corr_spm[k] = Re <S^+_j S^-_{j+d}>,
    with k = 0 entries <n_up>, <n_up n_dn>, 0. For a singlet, corr_spm = corr_same - corr_opp (= 2 <S^z S^z>).
    corr_dev: largest deviation of a single origin from the average (translation-invariance check)."""
    G = _G()
    n = s1.dim * G.scalar_doubles()
    v1, v2 = G.DVec(n), G.DVec(n)
    N = cl.N
    nbs = [nbmap(cl, d) for d in cluster_offsets(cl)]
    vals = np.zeros((3, N, N))                                       # (quantity, origin j, offset k)
    for j in range(N):
        coef = np.zeros(N, dtype=complex)
        coef[j] = 1.0
        G.apply_op(s0, s1, psi, v1, coef, 0, False, 0)                # c_{j,up} psi
        vals[0, j, 0] = G.dot(v1, v1)
        G.apply_op(s0, s1, psi, v2, coef, 3, False, 0)                # c_{j,up} n_{j,dn} psi
        vals[1, j, 0] = G.dot(v2, v2)
        for k, nb in enumerate(nbs, 1):
            G.apply_op(s0, s1, psi, v2, coef, 3, False, 0, nb, True)  # c_{j,up} n_{m,up} psi
            vals[0, j, k] = G.dot(v2, v2)
            G.apply_op(s0, s1, psi, v2, coef, 3, False, 0, nb, False)  # c_{j,up} n_{m,dn} psi
            vals[1, j, k] = G.dot(v2, v2)
            G.apply_op(s0, s1, psi, v2, coef, 4, False, 0, nb, False)  # S^-_m c_{j,dn} psi
            vals[2, j, k] = G.dot(v1, v2)                             # Re <c^dag_{j,up} S^-_m c_{j,dn}> = Re <S^+_j S^-_m>
    del v1, v2
    avg = vals.mean(axis=1)
    return dict(corr_offsets=np.array([(0, 0)] + cluster_offsets(cl)), corr_same=avg[0], corr_opp=avg[1],
                corr_spm=avg[2], corr_dev=float(np.abs(vals - avg[:, None, :]).max()))


def mgrid(cl, phi=(0.0, 0.0)):
    """The N momenta p with p.L_a = 2 pi (m_a + phi_a), in [0, 2 pi), ordered like Cluster.ks."""
    B = 2 * np.pi * np.linalg.inv(cl.A).T
    ps = {}
    for m1 in range(-cl.N, cl.N + 1):
        for m2 in range(-cl.N, cl.N + 1):
            p = B @ (np.array([m1, m2]) + np.asarray(phi, dtype=float))
            ps.setdefault(tuple(np.round(np.mod(p + 1e-9, 2 * np.pi) - 1e-9, 9)), np.mod(p + 1e-9, 2 * np.pi) - 1e-9)
    out = np.array(sorted(ps.values(), key=lambda p: (round(p[0], 6), round(p[1], 6))))
    assert len(out) == cl.N
    return out


def pgrid(cl):
    """Momenta of the periodic cluster (boson / density momenta carry no twist), ordered like Cluster.ks."""
    return mgrid(cl)


# ---------------------------------------------------------------- translations and the momentum content of |0>
def translations(cl):
    """Cluster translations t (displacement d_t = sites[t] - sites[0]) in the boundary-twist gauge of Cluster:
    T_t c^dag_r T_t^-1 = e^{-i theta.n} c^dag_{r'} with r + d_t = r' + A n. They commute with H for any twist and t'
    (not with bond patterns), and T_t has eigenvalue e^{-i P.d_t} on a state of total momentum P."""
    out = []
    for t in range(cl.N):
        d = cl.sites[t] - cl.sites[0]
        perm, ph = np.zeros(cl.N, dtype=np.int32), np.zeros(cl.N, dtype=complex)
        for i, r in enumerate(cl.sites):
            perm[i], n = cl.reduce(r + d)
            ph[i] = np.exp(-1j * cl.theta @ n)
        if not cl.cplx:
            ph = np.round(ph.real)                                 # theta in {0, pi}: phases +-1
        out.append((d, perm, ph))
    return out


def momentum_content(cl, sec, psi, ne, trans=None):
    """Weights p_P = <psi| Proj_P |psi> of the total momenta P (grid mgrid(cl, ne phi), phi = theta / 2 pi) in |psi>,
    from z_t = <psi|T_t|psi> = sum_P p_P e^{-i P.d_t}. Returns (P grid, p, z)."""
    G = _G()
    trans = translations(cl) if trans is None else trans
    tmp = G.DVec(psi.n)
    z = np.zeros(cl.N, dtype=complex)
    for t, (d, perm, ph) in enumerate(trans):
        G.apply_trans(sec, psi, tmp, perm, ph, 1.0)
        z[t] = complex(*G.dotc(psi, tmp))
    del tmp
    P = mgrid(cl, ne * cl.theta / (2 * np.pi))
    D = np.array([d for d, _, _ in trans], dtype=float)
    p = np.real(np.exp(1j * P @ D.T) @ z) / cl.N
    return P, p, z


def momentum_classes(cl, P):
    """Groups of momentum indices that one state of |0> can carry: {P, -P} with real arithmetic (a real state
    holds P and -P with equal weight), single momenta in complex mode."""
    if cl.cplx:
        return [[i] for i in range(len(P))]
    out, seen = [], set()
    for i in range(len(P)):
        if i in seen:
            continue
        j = next(j for j in range(len(P))                     # P_i + P_j in 2 pi Z^2
                 if np.allclose(np.mod((P[i] + P[j]) / (2 * np.pi) + 0.5, 1) - 0.5, 0, atol=1e-7))
        grp = sorted({i, j})
        seen.update(grp)
        out.append(grp)
    return out


def project_momenta(cl, sec, psi, P, idx, trans=None):
    """Proj |psi> onto the momenta P[idx]: sum_t c_t T_t |psi>, c_t = (1/N) sum_{P in idx} e^{i P.d_t} (a new DVec,
    not normalized)."""
    G = _G()
    trans = translations(cl) if trans is None else trans
    out, tmp = G.DVec(psi.n), G.DVec(psi.n)
    for d, perm, ph in trans:
        c = np.exp(1j * P[idx] @ np.asarray(d, dtype=float)).sum() / cl.N
        if not cl.cplx:
            assert abs(c.imag) < 1e-12, 'momentum class is not closed under P -> -P'
            c = c.real
        if abs(c) < 1e-15:
            continue
        G.apply_trans(sec, psi, tmp, perm, ph, c)
        G.axpy(out, 1.0, tmp)
    del tmp
    return out


# bilinears O_j = c^dag_{j,s2} c_{j,s1}: (s1, s2, shift of the intermediate sector, shift of the target sector)
BOSE = {'nu': (0, 0, (-1, 0), (0, 0)), 'nd': (1, 1, (0, -1), (0, 0)),
        'sp': (1, 0, (0, -1), (1, -1)), 'sm': (0, 1, (-1, 0), (-1, 1))}


def bose_seed(cl, s0, psi, f, op, secs, out):
    """out = sum_j f_j O_j |psi> for the on-site bilinear O = BOSE[op], built per site from two fermion operators
    (c_{j,s1}, then c^dag_{j,s2}) so that all signs come from apply_op. secs: dict shift -> Sector."""
    G = _G()
    s1, s2, mid, tgt = BOSE[op]
    v1 = G.DVec(secs[mid].dim * G.scalar_doubles())
    tmp = G.DVec(out.n)
    out.zero()
    for j in range(cl.N):
        if abs(f[j]) < 1e-15:
            continue
        e = np.zeros(cl.N, dtype=complex)
        e[j] = 1.0
        G.apply_op(s0, secs[mid], psi, v1, e, 0, False, s1)
        e[j] = f[j]
        G.apply_op(secs[mid], secs[tgt], v1, tmp, e, 0, True, s2)
        G.axpy(out, 1.0, tmp)
    del v1, tmp


def spin_charge(cl, s0, psi, U, m=200, log=print, t0=None):
    """Dynamical structure factors of |psi> at every periodic momentum p, poles (absolute energies) and weights of
    (1/N) <psi| O_p^dag (z - H)^-1 O_p |psi>, O_p = sum_j e^{i p.r_j} O_j, for
      'Sz' = (n_up - n_dn)/2,  'N' = n_up + n_dn (connected: the |psi> component is removed),  'Sp' = S^+,  'Sm' = S^-.
    Real H: cos and sin seeds, weights summed (exact for these diagonal spectra); complex H: plane-wave seed.
    For a singlet, Sp = Sm = 2 Sz."""
    G = _G()
    t0 = time.time() if t0 is None else t0
    nup, ndn = s0.nup, s0.ndn
    secs = {(0, 0): s0}
    for sh in {v for b in BOSE.values() for v in b[2:]}:
        if sh != (0, 0):
            secs[sh] = G.Sector(nup + sh[0], ndn + sh[1])
    ps = pgrid(cl)
    n0 = s0.dim * G.scalar_doubles()
    a, b, v = G.DVec(n0), G.DVec(n0), G.DVec(n0)
    out = dict(pgrid=ps)
    for ip, p in enumerate(ps):
        ph = cl.sites @ p
        seeds = [('exp', np.exp(1j * ph))] if cl.cplx else [('cos', np.cos(ph)), ('sin', np.sin(ph))]
        for trig, f in seeds:
            f = f / np.sqrt(cl.N)
            if trig == 'sin' and np.abs(f).max() < 1e-12:
                continue
            bose_seed(cl, s0, psi, f, 'nu', secs, a)
            bose_seed(cl, s0, psi, f, 'nd', secs, b)
            for op, (ca, cb) in (('Sz', (0.5, -0.5)), ('N', (1.0, 1.0))):
                v.zero()
                G.axpy(v, ca, a)
                G.axpy(v, cb, b)
                if op == 'N' and np.allclose(p, 0):
                    G.axpy(v, -G.dot(psi, v), psi)                   # connected: remove <N>|psi>
                out[f'BP_{op}_{ip}_{trig}'], out[f'BW_{op}_{ip}_{trig}'] = cfrac(s0, v, U, m)
            for op, key in (('sp', 'Sp'), ('sm', 'Sm')):
                tgt = secs[BOSE[op][3]]
                w = G.DVec(tgt.dim * G.scalar_doubles())
                bose_seed(cl, s0, psi, f, op, secs, w)
                out[f'BP_{key}_{ip}_{trig}'], out[f'BW_{key}_{ip}_{trig}'] = cfrac(tgt, w, U, m)
                del w
        log(f'  S(p,w) p={np.round(p / np.pi, 3)}pi done ({time.time() - t0:.1f}s)')
    del a, b, v
    return out


def _merge(acc, part, w):
    """Add the observables of one ground-state component with ensemble weight w: poles concatenated, weights scaled,
    equal-time correlations averaged (corr_dev: the largest)."""
    for key, v in part.items():
        if key.startswith(('W_', 'BW_')):
            acc[key] = np.concatenate([acc[key], w * v]) if key in acc else w * v
        elif key.startswith(('P_', 'BP_')):
            acc[key] = np.concatenate([acc[key], v]) if key in acc else v
        elif key in ('corr_same', 'corr_opp', 'corr_spm'):
            acc[key] = acc.get(key, 0.0) + w * v
        elif key == 'corr_dev':
            acc[key] = max(acc.get(key, 0.0), v)
        else:
            acc[key] = v


def on_device(v):
    """A ground component as a DVec: the split components of ground_components are kept on the host."""
    if not isinstance(v, np.ndarray):
        return v
    d = _G().DVec(v.size)
    d.from_numpy(v)
    return d


def ground_components(cl, sec, psi, U, ne, log=print, split=True, wtol=1e-6, gtol=1e-8):
    """Momentum content of the Lanczos ground state and its split into momentum classes (momentum_classes).

    Lanczos from one random vector returns a single state of a degenerate level, and its Ritz gap is the gap to the next
    distinct level, so a ground state degenerate across momenta is not visible there. If |psi> carries more than one
    class with weight > wtol, each class is projected out and normalized, and the observables are averaged with equal
    weight per momentum (the T -> 0 ensemble over the degenerate momenta, as ed2d_sym.run). Classes whose projected
    energy lies more than gtol |E0| above the lowest are dropped (admixture of a nearly degenerate level). A degeneracy
    within one momentum sector stays undetected. Returns (components [(vector, weight, momentum indices)], info dict for the
    npz); a split component is a host numpy array (device memory: only one is on the GPU at a time), so callers pass each
    through on_device()."""
    G = _G()
    if cl.pattern is not None:
        log('  momentum content: skipped (bond pattern breaks the translations)')
        return [(psi, 1.0, None)], dict(gs_checked=False)
    trans = translations(cl)
    P, p, _ = momentum_content(cl, sec, psi, ne, trans)
    classes = momentum_classes(cl, P)
    wcls = [float(p[c].sum()) for c in classes]
    live = [c for c, w in zip(classes, wcls) if w > wtol]
    info = dict(gs_checked=True, gs_P=P, gs_pP=p, gs_nclass=len(live), gs_sum=float(p.sum()), gs_wclass=np.zeros(len(P)))
    desc = ', '.join(f'{np.round(P[c[0]] / np.pi, 4).tolist()}pi{"(+-)" if len(c) > 1 else ""}: {w:.4f}'
                     for c, w in zip(classes, wcls) if w > wtol)
    assert abs(p.sum() - 1) < 1e-8 and p.min() > -1e-8, f'momentum content not a distribution (sum {p.sum()}, min {p.min()})'
    if len(live) == 1:
        log(f'  ground-state momentum {desc}')
        info['gs_wclass'][live[0]] = 1.0 / len(live[0])
        return [(psi, 1.0, live[0])], info
    nmom = sum(len(c) for c in live)
    log(f'  WARNING: ground state degenerate across momenta, Lanczos state = {desc}')
    if not split:
        log('  (split disabled: observables are those of this arbitrary mixture)')
        return [(psi, 1.0, None)], info
    comps, rmax = [], 0.0
    for c in live:
        v = project_momenta(cl, sec, psi, P, c, trans)
        nrm = np.sqrt(G.dot(v, v))
        G.scale(v, 1 / nrm)
        w_ = G.DVec(psi.n)
        G.hmul(sec, v, w_, U)
        E = G.dot(v, w_)
        G.axpy(w_, -E, v)
        res = np.sqrt(G.dot(w_, w_))
        rmax = max(rmax, res)
        del w_
        log(f'    class {np.round(P[c] / np.pi, 4).tolist()}pi: norm^2 {nrm ** 2:.6f}, E {E:.10f}, resid {res:.1e}')
        comps.append((v.to_numpy(), E, c))                         # parked on the host: on_device() before use
        del v
    Emin = min(E for _, E, _ in comps)
    keep = [x for x in comps if x[1] - Emin < gtol * max(1.0, abs(Emin))]  # higher classes: contamination of a near level
    for v, E, c in comps:
        if all(c is not k[2] for k in keep):
            log(f'    dropped class {np.round(P[c] / np.pi, 4).tolist()}pi: E - E_min = {E - Emin:.1e} > gtol')
    nmom = sum(len(c) for _, _, c in keep)
    out = []
    for v, E, c in keep:
        info['gs_wclass'][c] = 1.0 / nmom
        out.append((v, len(c) / nmom, c))
    del comps
    info.update(gs_nclass=len(keep), gs_resid_split=rmax)
    log(f'    ensemble: {len(keep)} class(es), weight 1/{nmom} per momentum')
    return out, info


def spectra(cl, secs, psi, kinds, ks_m, ks_p, spins, U, m, log=print, t0=None):
    """Poles and weights of every field and seed at the requested k for the ground state |psi> (keys P_/W_)."""
    t0 = time.time() if t0 is None else t0
    out = {}
    for s, ks, add in (('m', ks_m, False), ('p', ks_p, True)):
        sign = 1 if add else -1                                    # removal seed sum_j e^{-ik.r} c_j
        for ik in ks:
            ph = cl.sites @ cl.ks[ik]
            seeds = ([('exp', np.exp(1j * sign * ph))] if cl.cplx      # complex |0>: one plane-wave seed
                     else [('cos', np.cos(ph)), ('sin', sign * np.sin(ph))])
            for kind in kinds:
                for trig, f in seeds:
                    coef = f / np.sqrt(cl.N)
                    Ps, Ws = [], []
                    for sp_ in spins:
                        E, wts = green(secs['0'], secs[(sp_, s)], psi, coef, kind, add, U, m, cl=cl, spin=sp_)
                        Ps.append(E)
                        Ws.append(wts / len(spins))
                    out[f'P_{s}_{ik}_{kind}_{trig}'] = np.concatenate(Ps)
                    out[f'W_{s}_{ik}_{kind}_{trig}'] = np.concatenate(Ws)
            log(f'  side {s} k={np.round(cl.ks[ik] / np.pi, 3)}pi done ({time.time() - t0:.1f}s)')
    return out


def run(cl, tAA, tAB, tBB, U, nsig, kinds=('c', 'q', 'e', 'd'), m=200, ks_m=None, ks_p=None, log=print, ndn=None, spin0=False,
        corr=False, spinq=False, split=True):
    """Spectra of the fields at the requested k. Ground state in sector (N_up, N_dn) = (nsig, ndn), ndn = nsig by default.
    If N_up != N_dn (e.g. one hole, S_z = 1/2) both spins are computed and the stored poles/weights are the spin average
    (G_up + G_dn)/2, which is rotation invariant (same for every S_z member). Spin-up only fields (sf) need N_up = N_dn,
    or spin0=True: spin up only (weights not halved). By global spin flip G_dn(a, b) = G_up(b, a) with each field mapped to
    its flip image (sf -> c_up S^+), so the average of spin0 runs at (a, b) and (b, a) is the spin average
    (merge_spin0 in analyze_compress_nb.py).
    The ground state's momentum content is measured (ground_components; npz keys gs_*). If it is degenerate across
    momenta, every observable (spectra, corr, spinq) is the equal-weight average over the degenerate momenta, unless
    split=False."""
    G = _G()
    G.set_model(cl.N, *cl.coeffs(tAA, tAB, tBB))
    nup, ndn = nsig, (nsig if ndn is None else ndn)
    spins = (0,) if nup == ndn or spin0 else (0, 1)
    sm, sp, closed = cl.shells(nsig)
    ks_m = sm if ks_m is None else ks_m
    ks_p = sp if ks_p is None else ks_p
    t0 = time.time()
    out = dict(N=cl.N, A=cl.A, bc=np.array(cl.bc), theta=cl.theta, twisted=cl.twisted, sites=cl.sites, ks=cl.ks,
               pattern=str(cl.pattern), beta=cl.beta, tp=cl.tp, nup=nup, ndn=ndn,
               eps=cl.eps, tAA=tAA, tAB=tAB, tBB=tBB, U=U, nsig=nsig, n=(nup + ndn) / cl.N, closed=closed,
               ks_m=np.array(ks_m), ks_p=np.array(ks_p), kinds=np.array(kinds), spin0=bool(spin0 and nup != ndn))
    shift = {(0, 'm'): (-1, 0), (0, 'p'): (1, 0), (1, 'm'): (0, -1), (1, 'p'): (0, 1)}
    secs = {'0': G.Sector(nup, ndn)}
    for sp_ in spins:
        for side in ('m', 'p'):
            a, b = nup + shift[(sp_, side)][0], ndn + shift[(sp_, side)][1]
            if 0 <= a <= cl.N and 0 <= b <= cl.N:
                secs[(sp_, side)] = G.Sector(a, b)
    for side in ('p', 'm'):
        Es = []
        for sp_ in spins:
            if (sp_, side) in secs:
                E, _, info = lanczos_gs(secs[(sp_, side)], U, want=False)
                Es.append(E)
                log(f'  sector {side} spin {sp_} dim={secs[(sp_, side)].dim} E0={E:.10f} iters={info["iters"]} '
                    f'({time.time() - t0:.1f}s)')
        if Es:
            out[f'E0_{side}'] = min(Es)
    E0, psi, info = lanczos_gs(secs['0'], U)
    out.update(E0=E0, ritz_gap=info['ritz_gap'], resid=info['resid'])
    out['mu'] = (out['E0_p'] - out['E0_m']) / 2
    log(f'  ground ({nup},{ndn}) dim={secs["0"].dim} E0={E0:.10f} resid={info["resid"]:.1e} ritz_gap={info["ritz_gap"]:.2e} '
        f'iters={info["iters"]} mu={out["mu"]:.6f} ({time.time() - t0:.1f}s)')
    comps, ginfo = ground_components(cl, secs['0'], psi, U, nup + ndn, log=log, split=split)
    out.update(ginfo)
    if len(comps) > 1:
        del psi                                                    # the components replace the Lanczos state
    for ic, (phi, wc, cls) in enumerate(comps):
        phi = on_device(phi)
        if len(comps) > 1:
            log(f'  component {ic + 1}/{len(comps)} (weight {wc:.4f}) ({time.time() - t0:.1f}s)')
        part = {}
        if corr:
            assert nup == ndn, 'equal-time correlations assume N_up = N_dn'
            part.update(equal_time(cl, secs['0'], secs[(0, 'm')], phi))
            log(f'  equal-time correlations: <n_up>={part["corr_same"][0]:.6f} <n_up n_dn>={part["corr_opp"][0]:.6f} '
                f'translation dev={part["corr_dev"]:.1e} ({time.time() - t0:.1f}s)')
        if spinq:
            part.update(spin_charge(cl, secs['0'], phi, U, m, log=log, t0=t0))
        part.update(spectra(cl, secs, phi, kinds, ks_m, ks_p, spins, U, m, log=log, t0=t0))
        _merge(out, part, wc)
        del phi
    return out

# ---------------------------------------------------------------- analysis
def composition(r, side, ik, tol=1e-7, wmin=1e-8, pick='nearest', wsel=1.0):
    """Z_o of one pole and window sums; omega measured from mu.

    pick='nearest': the live pole nearest the Fermi level. pick='dominant': the pole with the largest Z_c + Z_q among
    those within |omega| < wsel (robust when a nearly degenerate ground state puts a weightless pole closest to mu).
    """
    E0, mu = float(r['E0']), float(r['mu'])
    sgn = 1 if side == 'p' else -1
    P, W = {}, {}
    for kind in ('c', 'q', 'e', 'd'):
        trigs = [t for t in ('cos', 'sin', 'exp') if f'P_{side}_{ik}_{kind}_{t}' in r]
        if not trigs:
            continue
        P[kind] = np.concatenate([r[f'P_{side}_{ik}_{kind}_{t}'] for t in trigs])
        W[kind] = np.concatenate([r[f'W_{side}_{ik}_{kind}_{t}'] for t in trigs])
    if 'c' not in P and 'q' not in P:                             # composite-only runs (e.g. --kinds SzC SfC ...)
        return None
    live = np.concatenate([P[k][W[k] > wmin] for k in ('c', 'q') if k in P])
    if live.size == 0:                                           # no weight at this k on this side
        return None
    Estar = live.min()
    if pick == 'dominant':
        cand = live[np.abs(sgn * (live - E0) - mu) < wsel]
        if len(cand):
            Estar = max(cand, key=lambda e: sum(W[k][np.abs(P[k] - e) < tol].sum() for k in ('c', 'q') if k in P))
    Z = {k: W[k][np.abs(P[k] - Estar) < tol].sum() for k in P}
    Z.setdefault('q', 0.0)                                        # electron-only runs (--kinds c)
    out = dict(omega=sgn * (Estar - E0) - mu, **{f'Z{k}': v for k, v in Z.items()})
    out['C'] = (Z['c'] - Z['q']) / (Z['c'] + Z['q'])
    if 'e' in Z and Z['e'] > 0:
        out['rho'] = np.sign(out['C']) * np.sqrt(Z['d'] / Z['e'])
    for Wn in (0.5, 1.0, 2.0):
        zc, zq = (W[k][np.abs(sgn * (P[k] - E0) - mu) < Wn].sum() if k in P else 0.0 for k in ('c', 'q'))
        out[f'C_W{Wn:g}'] = (zc - zq) / (zc + zq) if zc + zq > 0 else np.nan
    return out


# ---------------------------------------------------------------- CPU reference (interleaved basis, independent code path)
def cpu_ham(cl, S, tAA, tAB, tBB, U):
    """Sparse H on the interleaved basis states S (bit 2j: j up, 2j+1: j down) of ed_spectral.sector_states."""
    from scipy.sparse import coo_matrix, csr_matrix
    from ed_spectral import bit, popcount

    c0, c1, c2 = tAA, tAB - tAA, tAA - 2 * tAB + tBB
    rows, cols, vals = [], [], []
    for i, j, s in cl.bonds:
        for sp in range(2):
            for a, b in ((i, j), (j, i)):
                amp = s if a == i else np.conj(s)                # c^dag_a c_b
                ma, mb = 2 * a + sp, 2 * b + sp
                ok = (bit(S, mb) == 1) & (bit(S, ma) == 0)
                src = S[ok]
                lo, hi = min(ma, mb), max(ma, mb)
                between = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                sg = 1 - 2 * (popcount(src & between) & 1)
                na, nb = bit(src, 2 * a + 1 - sp), bit(src, 2 * b + 1 - sp)
                rows.append(np.searchsorted(S, src ^ (1 << ma) ^ (1 << mb)))
                cols.append(np.nonzero(ok)[0])
                vals.append(-sg * amp * (c0 + c1 * (na + nb) + c2 * na * nb))
    dbl = popcount(S & (S >> 1) & int('01' * cl.N, 2)).astype(float)
    n = len(S)
    H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    return H + csr_matrix((U * dbl, (np.arange(n),) * 2), shape=(n, n))


def cpu_low(H, k):
    """Lowest k eigenpairs, ascending (dense below dimension 3000)."""
    from scipy.sparse.linalg import eigsh
    if H.shape[0] <= 3000:
        E, V = np.linalg.eigh(H.toarray())
        return E[:k], V[:, :k]
    E, V = eigsh(H, k=k, which='SA', tol=1e-12)
    o = np.argsort(E)
    return E[o], V[:, o]


def cpu_reference(cl, tAA, tAB, tBB, U, nsig, ik_m, nlow=12):
    from ed_spectral import create_ops, sector_states

    ham = lambda S: cpu_ham(cl, S, tAA, tAB, tBB, U)
    low = cpu_low

    S0, Sm, Sp = (sector_states(cl.N, nsig + d, nsig) for d in (0, -1, 1))
    E0s, V0 = low(ham(S0), 2)
    g = V0[:, 0]
    out = dict(E0=E0s[0], gap0=E0s[1] - E0s[0], E0_m=low(ham(Sm), 1)[0][0], E0_p=low(ham(Sp), 1)[0][0])
    Em, Vm = low(ham(Sm), nlow)
    C, Q = create_ops(cl.N, Sm, S0)
    ph = np.exp(-1j * cl.sites @ cl.ks[ik_m]) / np.sqrt(cl.N)
    yc = sum(ph[j] * (C[j].T @ g) for j in range(cl.N))
    yq = sum(ph[j] * (Q[j].T @ g) for j in range(cl.N))
    oc, oq = Vm.conj().T @ yc, Vm.conj().T @ yq
    Zc, Zq = np.abs(oc) ** 2, np.abs(oq) ** 2
    live = np.nonzero(Zc + Zq > 1e-8)[0][0]
    grp = np.abs(Em - Em[live]) < 1e-7
    ue, ud = (oc - oq) / 2, (oc + oq) / 2
    out.update(Estar=Em[live], Zc=Zc[grp].sum(), Zq=Zq[grp].sum(), Ze=(np.abs(ue) ** 2)[grp].sum(),
               Zd=(np.abs(ud) ** 2)[grp].sum())
    return out


def _apply_modes(S, v, ops):
    """Apply fermion mode operators (mode, dagger) in the given order (first acts first) on sum_s v_s |S_s>, with
    Jordan-Wigner signs in the interleaved order; returns the surviving target states and amplitudes."""
    from ed_spectral import popcount
    S, a, ok = S.copy(), v.astype(complex), np.ones(len(S), bool)
    for mode, dag in ops:
        ok &= ((S >> mode) & 1) == (0 if dag else 1)
        a = a * (1 - 2 * (popcount(S & ((1 << mode) - 1)) & 1))
        S = S ^ (1 << mode)
    return S[ok], a[ok]


def cpu_field(cl, tAA, tAB, tBB, U, nsig, ik, kind, nlow=16, add=False):
    """CPU removal (add=False) or addition spectrum of field `kind` at k (explicit operators): energies, weights, total
    weight and first moment. Seeds as in run(): sum_j e^{-+ik.r_j} o_j^(dag) / sqrt(N)."""
    from ed_spectral import create_ops, sector_states
    S0, Sx = sector_states(cl.N, nsig, nsig), sector_states(cl.N, nsig + (1 if add else -1), nsig)
    g = cpu_low(cpu_ham(cl, S0, tAA, tAB, tBB, U), 1)[1][:, 0]
    Hx = cpu_ham(cl, Sx, tAA, tAB, tBB, U)
    Ex, Vx = cpu_low(Hx, nlow)
    C = create_ops(cl.N, S0, Sx)[0] if add else [c.T for c in create_ops(cl.N, Sx, S0)[0]]
    ph = np.exp((1j if add else -1j) * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
    y = np.zeros(len(Sx), dtype=complex)
    for w, k, dl, same in field_terms(kind):
        nb = np.arange(cl.N) if dl is None else nbmap(cl, dl)
        for j in range(cl.N):
            if k == 4:                       # o_j = c_{j,dn} c^dag_{m,dn} c_{m,up}, one mode at a time (first acts first)
                m = nb[j]
                ops = (((2 * j + 1, True), (2 * m + 1, False), (2 * m, True)) if add else
                       ((2 * m, False), (2 * m + 1, True), (2 * j + 1, False)))
                St, a = _apply_modes(S0, g, ops)
                np.add.at(y, np.searchsorted(Sx, St), w * ph[j] * a)
                continue
            occ = ((Sx >> (2 * nb[j] + (0 if same else 1))) & 1).astype(float)     # spin-up operator: s = up / down
            f = (np.ones_like(occ), 2 * occ - 1, 1 - occ, occ)[k]
            y += w * ph[j] * f * (C[j] @ g)
    ov = Vx.conj().T @ y
    return Ex, np.abs(ov) ** 2, float(np.vdot(y, y).real), float(np.vdot(y, Hx @ y).real)


def test_fields():
    """GPU vs CPU for neighbour-dressed fields, removal and addition: total weight, first moment, lowest live pole."""
    cases = [(Cluster((2, 0), (0, 3)), 1.0, 0.6, 0.3, 5.0, 3), (Cluster((3, 0), (0, 3)), 1.0, 1.0, 1.0, 8.0, 4),
             (Cluster((2, 2), (2, -2), bc=(-1, -1)), 1.0, 0.7, 1.4, 6.0, 4),
             (Cluster((3, 0), (0, 3), twist=(0.23 * np.pi, 0.61 * np.pi)), 1.0, 0.5, 0.2, 8.0, 4)]
    kinds = ('xo', 'xs', 'e+xo', 'd+xs', 'q+xo+xs', 'sf', 'e+sf', 'xs+sf', 'q+xo+sf')
    for cl, a, b, c, U, ns in cases:
        sm, sp, _ = cl.shells(ns)
        print(f'N={cl.N} A={cl.A.T.tolist()} complex={cl.cplx} t=({a},{b},{c}) U={U} nsig={ns}', flush=True)
        r = run(cl, a, b, c, U, ns, kinds=kinds, ks_m=sm[:1], ks_p=sp[:1], log=lambda s: None)
        E0 = float(r['E0'])
        for side, ik in (('m', sm[0]), ('p', sp[0])):
            for kd in kinds:
                P = np.concatenate([r[k] for k in r if k.startswith(f'P_{side}_{ik}_{kd}_')])
                W = np.concatenate([r[k] for k in r if k.startswith(f'W_{side}_{ik}_{kd}_')])
                Em, Wc, M0, M1 = cpu_field(cl, a, b, c, U, ns, ik, kd, add=side == 'p')
                live = Em[np.nonzero(Wc > 1e-8)[0][0]]
                wg, wc = W[np.abs(P - live) < 1e-7].sum(), Wc[np.abs(Em - live) < 1e-7].sum()
                print(f'  {side} {kd:8s} M0 gpu {W.sum():.10f} cpu {M0:.10f} | M1 gpu {(W * P).sum():+.9f} cpu {M1:+.9f}'
                      f' | E*-E0 {live - E0:+.6f} W gpu {wg:.10f} cpu {wc:.10f}', flush=True)


def test_patterns():
    """Bond-current patterns: GPU vs CPU (first removal/addition k) for e, d, e+di (complex seed), then a GPU scan over all
    k of X = sum_n u_e(n)* u_d(n): Im X = (Z_e + Z_d - Z_{e+di})/2, total and at the lowest live pole.
    PT-even patterns ('pte', 'pts') must give Im X = 0 at every k; 'ptb' need not (except at mirror-invariant k)."""
    def imx(P, W, kinds, E):
        tot = {kd: W[kd].sum() for kd in kinds}
        pole = {kd: W[kd][np.abs(P[kd] - E) < 1e-7].sum() for kd in kinds}
        return ((tot['e'] + tot['d'] - tot['e+di']) / 2, (pole['e'] + pole['d'] - pole['e+di']) / 2,
                np.sqrt(pole['e'] * pole['d']))

    cases = [(Cluster((4, 0), (0, 3), pattern='pte', beta=0.4), 1.0, 0.8, 0.6, 6.0, 3),
             (Cluster((4, 0), (0, 3), pattern='pts', beta=0.4), 1.0, 0.8, 0.6, 6.0, 3),
             (Cluster((4, 0), (0, 3), pattern='ptb', beta=0.4), 1.0, 0.8, 0.6, 6.0, 3)]
    kinds = ('e', 'd', 'e+di')
    for cl, a, b, c, U, ns in cases:
        sm, sp, _ = cl.shells(ns)
        print(f'N={cl.N} A={cl.A.T.tolist()} pattern={cl.pattern} beta={cl.beta} complex={cl.cplx} nsig={ns}', flush=True)
        allk = list(range(cl.N))
        r = run(cl, a, b, c, U, ns, kinds=kinds, ks_m=allk, ks_p=allk, log=lambda s: None)
        for side, ik in (('m', sm[0]), ('p', sp[0])):
            for kd in kinds:
                P, W = r[f'P_{side}_{ik}_{kd}_exp'], r[f'W_{side}_{ik}_{kd}_exp']
                Em, Wc, M0, M1 = cpu_field(cl, a, b, c, U, ns, ik, kd, add=side == 'p')
                print(f'  check {side} k={np.round(cl.ks[ik] / np.pi, 3)} {kd:5s} M0 gpu {W.sum():.10f} cpu {M0:.10f} | '
                      f'M1 gpu {(W * P).sum():+.9f} cpu {M1:+.9f}', flush=True)
        for side in ('m', 'p'):
            for ik in allk:
                P = {kd: r[f'P_{side}_{ik}_{kd}_exp'] for kd in kinds}
                W = {kd: r[f'W_{side}_{ik}_{kd}_exp'] for kd in kinds}
                live = np.concatenate([P[kd][W[kd] > 1e-8] for kd in ('e', 'd')])
                E = live.min()                                           # lowest excitation = pole nearest the Fermi level
                t, p_, sc = imx(P, W, kinds, E)
                print(f'  {side} k/pi=({cl.ks[ik][0] / np.pi:+.3f},{cl.ks[ik][1] / np.pi:+.3f})  Im X total {t:+.2e}  '
                      f'near-E_F pole {p_:+.2e}  (sqrt(Ze Zd) {sc:.2e})', flush=True)


def test_spin_tp():
    """Quick GPU vs CPU check (tiny clusters, M0 and M1 only) for t' and for N_up != N_dn ground states (spin average)."""
    from ed_spectral import sector_states
    cases = [(Cluster((2, 0), (0, 3), twist=(0.31 * np.pi, 0.17 * np.pi), tp=-0.3), 1.0, 0.8, 0.6, 6.0, 3, 2),
             (Cluster((3, 0), (0, 3), twist=(0.23 * np.pi, 0.61 * np.pi), tp=-0.3), 1.0, 1.0, 1.0, 8.0, 4, 3),
             (Cluster((3, 0), (0, 3), tp=-0.3), 1.0, 1.0, 1.0, 8.0, 4, 4)]
    kinds = ('c', 'q', 'e', 'd')
    for cl, a, b, c, U, nup, ndn in cases:
        ik = 1
        r = run(cl, a, b, c, U, nup, kinds=kinds, ks_m=[ik], ks_p=[ik], log=lambda s: None, ndn=ndn)
        S0 = sector_states(cl.N, nup, ndn)
        E, V = cpu_low(cpu_ham(cl, S0, a, b, c, U), 2)
        g = V[:, 0]
        print(f'N={cl.N} tp={cl.tp} complex={cl.cplx} (Nup,Ndn)=({nup},{ndn}) cpu E0 {E[0]:+.10f} gpu {float(r["E0"]):+.10f} '
              f'gap {E[1] - E[0]:.3f}', flush=True)
        spins = (0,) if nup == ndn else (0, 1)
        for side, add in (('m', False), ('p', True)):
            ph = np.exp((1j if add else -1j) * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
            for kd in kinds:
                k = KINDS[kd]
                M0 = M1 = 0.0
                for sp_ in spins:
                    d = (1 if add else -1)
                    Sx = sector_states(cl.N, nup + (d if sp_ == 0 else 0), ndn + (d if sp_ == 1 else 0))
                    Hx = cpu_ham(cl, Sx, a, b, c, U)
                    y = np.zeros(len(Sx), dtype=complex)
                    for j in range(cl.N):
                        St, amp = _apply_modes(S0, g, ((2 * j + sp_, add),))
                        occ = ((St >> (2 * j + 1 - sp_)) & 1).astype(float)
                        f = (np.ones_like(occ), 2 * occ - 1, 1 - occ, occ)[k]
                        np.add.at(y, np.searchsorted(Sx, St), ph[j] * f * amp)
                    M0 += np.vdot(y, y).real / len(spins)
                    M1 += np.vdot(y, Hx @ y).real / len(spins)
                P = np.concatenate([r[x] for x in r if x.startswith(f'P_{side}_{ik}_{kd}_')])
                W = np.concatenate([r[x] for x in r if x.startswith(f'W_{side}_{ik}_{kd}_')])
                print(f'  {side} {kd} M0 gpu {W.sum():.10f} cpu {M0:.10f} | M1 gpu {(W * P).sum():+.9f} cpu {M1:+.9f}',
                      flush=True)


def cpu_corr(cl, tAA, tAB, tBB, U, nsig):
    """CPU reference for equal_time (explicit operators, same averaging)."""
    from ed_spectral import sector_states
    S0 = sector_states(cl.N, nsig, nsig)
    g = cpu_low(cpu_ham(cl, S0, tAA, tAB, tBB, U), 1)[1][:, 0]
    occ = lambda S, mode: ((S >> mode) & 1).astype(float)
    p = np.abs(g) ** 2
    out = np.zeros((3, cl.N))
    for j, r in enumerate(cl.sites):
        out[0, 0] += p @ occ(S0, 2 * j) / cl.N
        out[1, 0] += p @ (occ(S0, 2 * j) * occ(S0, 2 * j + 1)) / cl.N
        for k, d in enumerate(cluster_offsets(cl), 1):
            m = cl.reduce(r + np.array(d))[0]
            out[0, k] += p @ (occ(S0, 2 * j) * occ(S0, 2 * m)) / cl.N
            out[1, k] += p @ (occ(S0, 2 * j) * occ(S0, 2 * m + 1)) / cl.N
            St, a = _apply_modes(S0, g, ((2 * m, False), (2 * m + 1, True), (2 * j + 1, False), (2 * j, True)))
            out[2, k] += np.real(np.vdot(g[np.searchsorted(S0, St)], a)) / cl.N    # <c^dag_ju c_jd c^dag_md c_mu>
    return out


def test_pfields():
    """GPU vs CPU for the momentum-resolved composites (register_pfield) and for equal_time."""
    cases = [(Cluster((2, 2), (2, -2)), 1.0, 1.0, 1.0, 8.0, 4), (Cluster((2, 2), (2, -2), tp=-0.3), 1.0, 1.0, 1.0, 6.0, 3),
             (Cluster((4, 0), (0, 2), tp=-0.3), 1.0, 1.0, 1.0, 8.0, 3),
             (Cluster((4, 0), (0, 2), twist=(0.31 * np.pi, 0.17 * np.pi)), 1.0, 1.0, 1.0, 7.0, 4),
             (Cluster((4, 1), (0, 2), bc=(-1, 1), tp=-0.3), 1.0, 1.0, 1.0, 8.0, 3)]
    kinds = ('SzQ', 'SfQ', 'RQ', 'e+SzQ', 'd+SfQ', 'SzQ+SfQ', 'SzQ+RQ', 'SzP', 'RP')
    for i, (cl, a, b, c, U, ns) in enumerate(cases):
        if i == len(cases) - 1:            # sheared (4,1),(0,2): Q absent, explicit set of its nearest momenta
            register_pfield(cl, 'Q', None, pts=[(0.75, 1), (-0.75, 1)])
            register_pfield(cl, 'P', None, pts=[(1, 0)])
        else:
            register_pfield(cl, 'Q', (1, 1))
            register_pfield(cl, 'P', (1, 0))
        sm, sp, _ = cl.shells(ns)
        print(f'N={cl.N} A={cl.A.T.tolist()} complex={cl.cplx} tp={cl.tp} U={U} nsig={ns}', flush=True)
        r = run(cl, a, b, c, U, ns, kinds=kinds, ks_m=sm[:1], ks_p=sp[:1], log=lambda s: None, corr=True)
        E0 = float(r['E0'])
        for side, ik in (('m', sm[0]), ('p', sp[0])):
            for kd in kinds:
                P = np.concatenate([r[k] for k in r if k.startswith(f'P_{side}_{ik}_{kd}_')])
                W = np.concatenate([r[k] for k in r if k.startswith(f'W_{side}_{ik}_{kd}_')])
                Em, Wc, M0, M1 = cpu_field(cl, a, b, c, U, ns, ik, kd, add=side == 'p')
                print(f'  {side} {kd:8s} M0 gpu {W.sum():.10f} cpu {M0:.10f} | M1 gpu {(W * P).sum():+.9f} cpu {M1:+.9f}',
                      flush=True)
        ref = cpu_corr(cl, a, b, c, U, ns)
        gpu = np.array([r['corr_same'], r['corr_opp'], r['corr_spm']])
        su2 = np.abs(r['corr_spm'][1:] - (r['corr_same'][1:] - r['corr_opp'][1:])).max()
        print(f'  corr max|gpu-cpu| = {np.abs(gpu - ref).max():.2e}  SU(2) |spm-(same-opp)| = {su2:.2e}  '
              f'translation dev = {r["corr_dev"]:.1e}', flush=True)


def cpu_spinq(cl, tAA, tAB, tBB, U, nsig, p):
    """CPU reference for spin_charge at momentum p: total weight and first moment (absolute energy) per spectrum."""
    from ed_spectral import sector_states
    S0 = sector_states(cl.N, nsig, nsig)
    g = cpu_low(cpu_ham(cl, S0, tAA, tAB, tBB, U), 1)[1][:, 0]
    f = np.exp(1j * cl.sites @ p) / np.sqrt(cl.N)
    occ = lambda mode: ((S0 >> mode) & 1).astype(float)
    nu = sum(f[j] * occ(2 * j) for j in range(cl.N))
    nd = sum(f[j] * occ(2 * j + 1) for j in range(cl.N))
    H0 = cpu_ham(cl, S0, tAA, tAB, tBB, U)
    res = {}
    for op, y in (('Sz', 0.5 * (nu - nd) * g), ('N', (nu + nd) * g)):
        if op == 'N' and np.allclose(p, 0):
            y = y - np.vdot(g, y) * g
        res[op] = (float(np.vdot(y, y).real), float(np.vdot(y, H0 @ y).real))
    for key, (s1, s2, _, tgt) in (('Sp', BOSE['sp']), ('Sm', BOSE['sm'])):
        Sx = sector_states(cl.N, nsig + tgt[0], nsig + tgt[1])
        y = np.zeros(len(Sx), dtype=complex)
        for j in range(cl.N):                                           # c_{j,s1} first, then c^dag_{j,s2}
            St, a = _apply_modes(S0, g, ((2 * j + s1, False), (2 * j + s2, True)))
            np.add.at(y, np.searchsorted(Sx, St), f[j] * a)
        Hx = cpu_ham(cl, Sx, tAA, tAB, tBB, U)
        res[key] = (float(np.vdot(y, y).real), float(np.vdot(y, Hx @ y).real))
    return res


def test_spinq():
    """GPU vs CPU for spin_charge: total weight and first moment of S^zz, N, S^+-, S^-+ at every p."""
    cases = [(Cluster((2, 2), (2, -2)), 1.0, 1.0, 1.0, 8.0, 4), (Cluster((4, 0), (0, 2), tp=-0.3), 1.0, 1.0, 1.0, 8.0, 3),
             (Cluster((4, 0), (0, 2), twist=(0.31 * np.pi, 0.17 * np.pi)), 1.0, 1.0, 1.0, 7.0, 4),
             (Cluster((4, 1), (0, 2), bc=(-1, 1), tp=-0.3), 1.0, 1.0, 1.0, 8.0, 3)]
    for cl, a, b, c, U, ns in cases:
        print(f'N={cl.N} A={cl.A.T.tolist()} complex={cl.cplx} tp={cl.tp} U={U} nsig={ns}', flush=True)
        r = run(cl, a, b, c, U, ns, kinds=(), ks_m=[], ks_p=[], log=lambda s: None, spinq=True)
        worst = 0.0
        for ip, p in enumerate(r['pgrid']):
            ref = cpu_spinq(cl, a, b, c, U, ns, p)
            for op in ('Sz', 'N', 'Sp', 'Sm'):
                P = np.concatenate([r[k] for k in r if k.startswith(f'BP_{op}_{ip}_')] or [np.zeros(0)])
                W = np.concatenate([r[k] for k in r if k.startswith(f'BW_{op}_{ip}_')] or [np.zeros(0)])
                d0, d1 = abs(W.sum() - ref[op][0]), abs((W * P).sum() - ref[op][1])
                worst = max(worst, d0, d1)
                if ip < 2 or d0 > 1e-8 or d1 > 1e-7:
                    print(f'  p={np.round(p / np.pi, 3)} {op:2s} M0 gpu {W.sum():.10f} cpu {ref[op][0]:.10f} | '
                          f'M1 gpu {(W * P).sum():+.9f} cpu {ref[op][1]:+.9f}', flush=True)
        print(f'  worst |gpu - cpu| over all p and spectra: {worst:.2e}', flush=True)


def test():
    cases = [
        (Cluster((2, 0), (0, 3)), 1.0, 1.0, 1.0, 4.0, 3),
        (Cluster((2, 0), (0, 3)), 1.0, 0.6, 0.3, 5.0, 3),
        (Cluster((2, 2), (2, -2), bc=(-1, -1)), 1.0, 0.7, 1.4, 6.0, 4),
        (Cluster((3, 0), (0, 3)), 1.0, 0.5, 0.2, 8.0, 5),
        (Cluster((3, 1), (-1, 3), bc=(1, -1)), 1.0, 1.3, 0.8, 3.0, 4),
        (Cluster((12, 0), (0, 1)), 1.0, 1.0, 1.0, 8.0, 3),       # 1D: rho = +0.136 in results/proj_L12_hubbard.txt
        (Cluster((2, 0), (0, 3), twist=(0.37 * np.pi, 0.81 * np.pi)), 1.0, 1.0, 1.0, 4.0, 3),
        (Cluster((3, 0), (0, 3), twist=(0.23 * np.pi, 0.61 * np.pi)), 1.0, 0.5, 0.2, 8.0, 4),
        (Cluster((3, 1), (-1, 3), twist=(0.71 * np.pi, 0.17 * np.pi)), 1.0, 1.3, 0.8, 3.0, 5),
        (Cluster((8, 0), (0, 1), twist=(0.45 * np.pi, 0.0)), 1.0, 0.6, 0.3, 6.0, 3),
    ]
    for cl, a, b, c, U, ns in cases:
        sm, _, closed = cl.shells(ns)
        print(f'N={cl.N} A={cl.A.T.tolist()} theta/pi={np.round(cl.theta / np.pi, 3).tolist()} complex={cl.cplx} '
              f't=({a},{b},{c}) U={U} nsig={ns} closed={closed} bonds={len(cl.bonds)}', flush=True)
        r = run(cl, a, b, c, U, ns, ks_m=sm[:1], ks_p=[], log=lambda s: None)
        ref = cpu_reference(cl, a, b, c, U, ns, sm[0])
        g = composition(r, 'm', sm[0])
        print(f'  E0   gpu {r["E0"]:+.10f} cpu {ref["E0"]:+.10f}   (cpu gap0 {ref["gap0"]:.1e})')
        print(f'  E0-  gpu {r["E0_m"]:+.10f} cpu {ref["E0_m"]:+.10f}   E0+ gpu {r["E0_p"]:+.10f} cpu {ref["E0_p"]:+.10f}')
        Eg = float(r['E0']) - (g['omega'] + float(r['mu']))
        print(f'  E*   gpu {Eg:+.10f} cpu {ref["Estar"]:+.10f}')
        print('  Z    ' + '  '.join(f'{k}: gpu {g["Z" + k]:.8f} cpu {ref["Z" + k]:.8f}' for k in 'cqed'))
        print(f'  rho  gpu {g["rho"]:+.6f} cpu {np.sign(ref["Zc"] - ref["Zq"]) * np.sqrt(ref["Zd"] / ref["Ze"]):+.6f}',
              flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['test', 'test_fields', 'test_patterns', 'test_spin_tp', 'test_pfields', 'test_spinq', 'run'])
    p.add_argument('--L1', type=int, nargs=2, default=[4, 0])
    p.add_argument('--L2', type=int, nargs=2, default=[0, 4])
    p.add_argument('--bc', type=int, nargs=2, default=[1, 1])
    p.add_argument('--kinds', nargs='+', default=['c', 'q', 'e', 'd'], help='fields (FIELDS names or + sums)')
    p.add_argument('--twist', type=float, nargs=2, default=None, help='boundary twist (theta1, theta2) in units of pi')
    p.add_argument('--nsig', type=int, nargs='+', default=[5])
    p.add_argument('--tAA', type=float, default=1.0)
    p.add_argument('--tAB', type=float, default=1.0)
    p.add_argument('--tBB', type=float, default=1.0)
    p.add_argument('--U', type=float, default=8.0)
    p.add_argument('--m', type=int, default=200)
    p.add_argument('--reps', action='store_true', help='one k per square-lattice point-group star of each shell')
    p.add_argument('--allk', action='store_true',
                   help='removal and addition at one k per point-group star of the whole zone (all k if twisted)')
    p.add_argument('--tp', type=float, default=0.0, help="next-nearest-neighbour hopping t' (scales all three channels)")
    p.add_argument('--ndn', type=int, default=None, help='N_dn of the ground state (default N_up = nsig); e.g. one hole')
    p.add_argument('--spin0', action='store_true', help='N_up != N_dn: spin up only (pair with the (ndn, nsig) run)')
    p.add_argument('--fullk', action='store_true', help='removal and addition at every k of the cluster (no star reduction)')
    p.add_argument('--pattern', choices=sorted(Cluster.PATTERNS), default=None, help='bond-current pattern (Cluster)')
    p.add_argument('--beta', type=float, default=0.0, help='pattern amplitude (radians)')
    p.add_argument('--out', default='results/ed2d')
    p.add_argument('--pfield', nargs=3, action='append', default=[], metavar=('TAG', 'PX', 'PY'),
                   help='register Sz<TAG>, Sf<TAG>, R<TAG> at momentum (PX, PY) pi (register_pfield); repeatable')
    p.add_argument('--pset', nargs='+', action='append', default=[], metavar='TAG PX PY',
                   help='like --pfield but averaged over the explicit momenta (PX1 PY1 PX2 PY2 ...) pi; repeatable')
    p.add_argument('--corr', action='store_true', help='also store equal-time correlations (equal_time)')
    p.add_argument('--nok', action='store_true', help='no spectra (ground state, mu and --corr only)')
    p.add_argument('--spinq', action='store_true', help='also store S^zz, S^+-, S^-+ and N(p, w) at every p (spin_charge)')
    p.add_argument('--no-split', action='store_true',
                   help='keep the Lanczos mixture when the ground state is degenerate across momenta (default: average them)')
    args = p.parse_args()
    if args.mode == 'test_pfields':
        test_pfields()
        sys.exit()
    if args.mode == 'test_spinq':
        test_spinq()
        sys.exit()
    if args.mode == 'test':
        test()
        sys.exit()
    if args.mode == 'test_fields':
        test_fields()
        sys.exit()
    if args.mode == 'test_patterns':
        test_patterns()
        sys.exit()
    if args.mode == 'test_spin_tp':
        test_spin_tp()
        sys.exit()
    os.makedirs(args.out, exist_ok=True)
    cl = Cluster(args.L1, args.L2, args.bc, twist=None if args.twist is None else np.pi * np.array(args.twist),
                 pattern=args.pattern, beta=args.beta, tp=args.tp)
    for tag, px, py in args.pfield:
        register_pfield(cl, tag, (float(px), float(py)))
    for tag, *xy in args.pset:
        assert xy and len(xy) % 2 == 0, '--pset TAG PX1 PY1 [PX2 PY2 ...]'
        register_pfield(cl, tag, None, pts=[(float(xy[i]), float(xy[i + 1])) for i in range(0, len(xy), 2)])

    def reps(ks):
        star = {}
        for ik in ks:
            k = np.abs(np.mod(cl.ks[ik] + np.pi, 2 * np.pi) - np.pi)
            star.setdefault(tuple(np.round(sorted(k), 6)), ik)
        return list(star.values())

    for ns in args.nsig:
        print(f'{cl.name()} N={cl.N} nsig={ns} t=({args.tAA},{args.tAB},{args.tBB}) U={args.U}', flush=True)
        sm, sp, closed = cl.shells(ns)
        if not closed:
            print('  warning: open shell at U = 0; the ground state may be degenerate', flush=True)
        if args.reps and not cl.twisted:                          # a twist breaks the point group
            sm, sp = reps(sm), reps(sp)
        if args.allk:
            sm = sp = list(range(cl.N)) if cl.twisted or cl.pattern else reps(range(cl.N))
        if args.fullk:
            sm = sp = list(range(cl.N))
        if args.nok:
            sm = sp = []
        r = run(cl, args.tAA, args.tAB, args.tBB, args.U, ns, kinds=tuple(args.kinds), m=args.m, ks_m=sm, ks_p=sp,
                log=lambda s: print(s, flush=True), ndn=args.ndn, spin0=args.spin0, corr=args.corr, spinq=args.spinq,
                split=not args.no_split)
        nt = f'n{ns}' if args.ndn is None or args.ndn == ns else f'n{ns}_{args.ndn}' + ('_s0' if args.spin0 else '')
        fn = os.path.join(args.out, f'{cl.name()}_tAA{args.tAA:g}_tAB{args.tAB:g}_tBB{args.tBB:g}_U{args.U:g}_{nt}.npz')
        np.savez_compressed(fn, **r)
        for side in ('m', 'p'):
            for ik in r[f'ks_{side}']:
                c = composition(r, side, ik)
                if c is None:
                    continue
                print(f'  {side} k={np.round(cl.ks[ik] / np.pi, 3)}pi omega={c["omega"]:+.4f} Zc={c["Zc"]:.4f} '
                      f'Zq={c["Zq"]:.4f} C={c["C"]:+.4f} rho={c.get("rho", np.nan):+.4f} C_W1={c["C_W1"]:+.4f}')
        print(f'  saved {fn}', flush=True)
