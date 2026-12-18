"""Momentum-sector GPU ED of the generalized Hubbard model (translation symmetry; cuda_ed/ed2d_sym.cu).

Step 1 of the symmetric code: basis, H|x> and ground states per total momentum K, checked against the full-basis code.

Gauge: a twist theta (Cluster.theta) is spread uniformly over the bonds, c~_r = e^{-i kappa.r} c_r with A^T kappa = theta,
so the bond amplitude of c~^dag_i c~_j with r_j = r_i + delta is e^{i kappa.delta} (times t'/correlated-hopping weights)
and every translation is a plain site permutation. K is the momentum in this periodic gauge, K = 2 pi A^{-T} m; in the
original gauge the state carries K + N_e kappa. Energies do not depend on the gauge.

  python python/ed2d_sym.py test                     # small clusters: per-K spectra vs CPU projector reference
  python python/ed2d_sym.py gs --L1 4 0 --L2 0 4 --nup 5 --ndn 5 --U 8 [--tp -0.3] [--twist 0.3333 0.3333 | --bc 1 1]
                               [--ks 0 3 ...] [--full]  # ground state per K (all K by default); --full: full basis too
  python python/ed2d_sym.py bench --L1 4 0 --L2 0 4 --nup 5 --ndn 5 [--full] [--reps 5]   # time H|x>
  python python/ed2d_sym.py test_fields              # spectra of c q e d and dressed fields vs the full-basis GPU code
  python python/ed2d_sym.py test_degenerate          # ground states degenerate across momenta: ed2d.run split vs sectors
  python python/ed2d_sym.py run --L1 4 2 --L2 -2 4 --nup 8 --ndn 8 --U 8 [--kinds c q e d] [--fullk] [--out DIR]
      spectra as ed2d.py run (same npz keys, plane-wave seeds 'exp'); the ground state is searched over all K and
      degenerate momenta are averaged (T -> 0 ensemble).
Fields: o_j = c_j ... in the original gauge are e^{i kappa.r_j} c~_j ... here, so a seed sum_j e^{-+ik.r_j} o_j^(dag)
becomes the plane wave e^{-+i(k - kappa).r_j} in the periodic gauge, which maps K onto K -+ (k - kappa).
--twist is in units of pi, as in ed2d.py.
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed2d  # noqa: E402  (also puts the compiled-module folder on sys.path)
from ed2d import Cluster  # noqa: E402


def _S():
    import ed2d_sym
    return ed2d_sym


# ---------------------------------------------------------------- model: uniform gauge, translation group, momenta
class SymModel:
    def __init__(self, cl, tAA=1.0, tAB=1.0, tBB=1.0, deltas=((1, 0), (0, 1))):
        if cl.pattern is not None:
            raise ValueError('bond patterns break translation symmetry')
        self.cl, self.N = cl, cl.N
        self.tAA, self.tAB, self.tBB = tAA, tAB, tBB
        self.kappa = np.linalg.solve(cl.A.T.astype(float), np.asarray(cl.theta, dtype=float))
        wdl = {tuple(dl): 1.0 for dl in deltas}
        if cl.tp != 0.0:
            wdl.update({(1, 1): cl.tp, (1, -1): cl.tp})
        bonds = {}
        for i, r in enumerate(cl.sites):
            for dl, wt in wdl.items():
                j, _ = cl.reduce(r + np.array(dl))
                if j == i:
                    continue
                s = wt * np.exp(1j * self.kappa @ np.array(dl, dtype=float))   # amplitude of c~^dag_i c~_j
                key = (min(i, j), max(i, j))
                bonds[key] = bonds.get(key, 0) + (s if i < j else np.conj(s))
        self.bonds = [(i, j, s) for (i, j), s in sorted(bonds.items()) if abs(s) > 1e-12]
        self.disp = cl.sites - cl.sites[0]                                   # translation t moves by disp[t]
        self.perm = np.array([[cl.reduce(r + d)[0] for r in cl.sites] for d in self.disp], dtype=np.int32)
        B = 2 * np.pi * np.linalg.inv(cl.A).T
        ks = {}
        for m1 in range(-self.N, self.N + 1):
            for m2 in range(-self.N, self.N + 1):
                k = np.mod(B @ np.array([m1, m2]) + 1e-9, 2 * np.pi) - 1e-9
                ks.setdefault(tuple(np.round(k, 9)), k)
        self.Ks = np.array(sorted(ks.values(), key=lambda k: (round(k[0], 6), round(k[1], 6))))
        assert len(self.Ks) == self.N

    def chi(self, iK):
        """T_t eigenvalue e^{-i K.r_t} of momentum K."""
        return np.exp(-1j * self.disp @ self.Ks[iK])

    def K_orig(self, iK, ne):
        """Momentum of the sector in the original (boundary-twist) gauge, units of pi, in [0, 2)."""
        k = self.Ks[iK] + ne * self.kappa
        return np.round(np.mod(k / np.pi + 1e-9, 2) - 1e-9, 4)

    def coeffs(self):
        bi = np.array([b[0] for b in self.bonds], dtype=np.int32)
        bj = np.array([b[1] for b in self.bonds], dtype=np.int32)
        s = np.array([b[2] for b in self.bonds], dtype=complex)
        one = np.ones(len(bi))
        c = (self.tAA, self.tAB - self.tAA, self.tAA - 2 * self.tAB + self.tBB)
        return bi, bj, one * c[0], one * c[1], one * c[2], s.real.copy(), s.imag.copy()

    def load(self):
        S = _S()
        S.set_model(self.N, *self.coeffs())
        S.set_group(self.perm)
        return S

    def sector(self, nup, ndn, iK):
        key = (nup, ndn, iK)
        if not hasattr(self, '_secs'):
            self._secs = {}
        if key not in self._secs:
            self._secs[key] = _S().SymSector(nup, ndn, self.chi(iK))
        return self._secs[key]

    def drop_sectors(self):
        self._secs = {}

    def seed(self, ik, add):
        """Plane-wave seed of ed2d.run (sum_j e^{-+ik.r_j} o_j^(dag) / sqrt(N), k = cl.ks[ik]) in the periodic gauge."""
        r = self.cl.sites
        k = self.cl.ks[ik]
        ph = (1j * r @ k - 1j * r @ self.kappa) if add else (-1j * r @ k + 1j * r @ self.kappa)
        return np.exp(ph) / np.sqrt(self.N)

    def target(self, iK, coef, tol=1e-10):
        """Momentum index K' reached from K by sum_j coef_j o_j (o_j translation covariant): coef_t must equal
        lambda chi_K(t) chi_K'(t)^*."""
        ch = self.chi(iK)
        lam = np.array([np.sum(coef * np.conj(ch) * self.chi(q)) / self.N for q in range(self.N)])
        q = int(np.argmax(np.abs(lam)))
        res = np.linalg.norm(coef - lam[q] * ch * np.conj(self.chi(q)))
        if res > tol * max(1.0, np.linalg.norm(coef)):
            raise ValueError(f'seed is not a plane wave between momentum sectors (residual {res:.1e})')
        return q

    def check_nb(self, nb):
        """Dressing map must commute with the translations: nb[t(j)] = t(nb[j])."""
        P = self.perm
        if not np.array_equal(nb[P], P[:, nb]):
            raise ValueError('neighbour map is not translation covariant')


# ---------------------------------------------------------------- Lanczos (energies)
def lanczos_E(sec, U, nev=2, maxit=1500, tol=1e-10, seed=7, check=10):
    """Lowest Ritz values of the sector (ground converged to tol); info: iterations, time."""
    S = _S()
    n = 2 * sec.dim
    if sec.dim == 0:
        return np.array([np.inf]), dict(iters=0)
    v, vp, w = S.DVec(n), S.DVec(n), S.DVec(n)
    v.random(seed)
    S.scale(v, 1 / np.sqrt(S.dot(v, v)))
    al, be = [], []
    t0 = time.time()
    for it in range(maxit):
        S.hmul(sec, v, w, U)
        if it:
            S.axpy(w, -be[-1], vp)
        a = S.dot(w, v)
        S.axpy(w, -a, v)
        al.append(a)
        b = np.sqrt(max(S.dot(w, w), 0.0))
        if (it + 1) % check == 0 or b < 1e-12 or len(al) == sec.dim:
            ev, Sv = eigh_tridiagonal(np.array(al), np.array(be))
            if abs(b * Sv[-1, 0]) < tol * max(1, abs(ev[0])) or b < 1e-12 or len(al) == sec.dim:
                break
        be.append(b)
        vp, v, w = v, w, vp
        S.scale(v, 1 / b)
    else:
        raise RuntimeError('Lanczos not converged')
    return ev[:nev], dict(iters=len(al), time=time.time() - t0)


def lanczos_gs(sec, U, want=True, maxit=1500, tol=1e-10, seed=7, check=10):
    """Ground state of the sector (as ed2d.lanczos_gs): E, psi (DVec or None), info."""
    S = _S()
    n = 2 * sec.dim
    v, vp, w = S.DVec(n), S.DVec(n), S.DVec(n)

    def start(x):
        x.random(seed)
        S.scale(x, 1 / np.sqrt(S.dot(x, x)))

    start(v)
    al, be = [], []
    for it in range(maxit):
        S.hmul(sec, v, w, U)
        if it:
            S.axpy(w, -be[-1], vp)
        a = S.dot(w, v)
        S.axpy(w, -a, v)
        al.append(a)
        b = np.sqrt(max(S.dot(w, w), 0.0))
        if (it + 1) % check == 0 or b < 1e-12 or len(al) == sec.dim:
            ev, Sv = eigh_tridiagonal(np.array(al), np.array(be))
            res = b * abs(Sv[-1, 0])
            if res < tol * max(1, abs(ev[0])) or b < 1e-12 or len(al) == sec.dim:
                break
        be.append(b)
        vp, v, w = v, w, vp
        S.scale(v, 1 / b)
    else:
        raise RuntimeError(f'Lanczos not converged: res {res:.2e}')
    info = dict(iters=len(al), ritz_gap=ev[1] - ev[0] if len(ev) > 1 else np.nan)
    if not want:
        return ev[0], None, info
    s = Sv[:, 0]
    psi = S.DVec(n)
    start(v)
    vp.zero()
    for j in range(len(al)):
        S.axpy(psi, s[j], v)
        if j == len(al) - 1:
            break
        S.hmul(sec, v, w, U)
        if j:
            S.axpy(w, -be[j - 1], vp)
        S.axpy(w, -al[j], v)
        S.scale(w, 1 / be[j])
        vp, v, w = v, w, vp
    S.scale(psi, 1 / np.sqrt(S.dot(psi, psi)))
    S.hmul(sec, psi, w, U)
    E = S.dot(psi, w)
    S.axpy(w, -E, psi)
    info['resid'] = np.sqrt(S.dot(w, w))
    return E, psi, info


def cfrac(sec, v, U, m=200):
    """Poles and weights of <v| (z - H)^-1 |v> (Lanczos continued fraction, as ed2d.cfrac); v is overwritten."""
    S = _S()
    n2 = S.dot(v, v)
    if n2 < 1e-26:
        return np.zeros(0), np.zeros(0)
    S.scale(v, 1 / np.sqrt(n2))
    vp, w = S.DVec(v.n), S.DVec(v.n)
    al, be = [], []
    for it in range(m):
        S.hmul(sec, v, w, U)
        if it:
            S.axpy(w, -be[-1], vp)
        a = S.dot(w, v)
        S.axpy(w, -a, v)
        al.append(a)
        b = np.sqrt(max(S.dot(w, w), 0.0))
        if b < 1e-10 or it == m - 1:
            break
        be.append(b)
        vp, v, w = v, w, vp
        S.scale(v, 1 / b)
    ev, Sv = eigh_tridiagonal(np.array(al), np.array(be))
    return ev, n2 * Sv[0] ** 2


def field_seed(model, iK, psi, kind, coef, add, spin, nup, ndn):
    """sum_j coef_j o_j^(dag) |psi> for the FIELDS name kind ('+'-sums allowed); coef in the periodic gauge.
    Returns (target momentum index, target sector, DVec)."""
    S = _S()
    q = model.target(iK, coef)
    dn = 1 if add else -1
    tn = (nup + dn, ndn) if spin == 0 else (nup, ndn + dn)
    src, tgt = model.sector(nup, ndn, iK), model.sector(*tn, q)
    terms = ed2d.field_terms(kind)
    v = S.DVec(2 * tgt.dim)
    tmp = S.DVec(2 * tgt.dim) if len(terms) > 1 else v           # single term: no scratch vector
    for w, k, dl, same in terms:
        nb = None
        if dl is not None:
            nb = ed2d.nbmap(model.cl, dl)
            model.check_nb(nb)
        S.apply_op(src, tgt, psi, tmp, np.ascontiguousarray(coef * w, dtype=complex), k, add, spin, nb, same)
        if tmp is not v:
            S.axpy(v, 1.0, tmp)
    del tmp
    return q, tgt, v


def dense(sec, U):
    """Sector matrix from H|e_c> (small sectors only)."""
    S = _S()
    n = sec.dim
    x, y = S.DVec(2 * n), S.DVec(2 * n)
    M = np.zeros((n, n), dtype=complex)
    e = np.zeros(2 * n)
    for c in range(n):
        e[:] = 0
        e[2 * c] = 1
        x.from_numpy(e)
        S.hmul(sec, x, y, U)
        z = y.to_numpy()
        M[:, c] = z[0::2] + 1j * z[1::2]
    return M


# ---------------------------------------------------------------- CPU reference: projectors in the full Fock basis
def _ref_spectra(model, nup, ndn, U):
    """Per-K spectra from P_K H P_K in the full interleaved basis (uniform gauge), plus the full spectrum in the
    original gauge (ed2d.cpu_ham). Independent of the representative machinery."""
    from types import SimpleNamespace
    from ed_spectral import sector_states
    cl, N = model.cl, model.N
    S = sector_states(N, nup, ndn)
    n = len(S)
    args = (model.tAA, model.tAB, model.tBB, U)
    from scipy.sparse import csc_matrix
    Hu = ed2d.cpu_ham(SimpleNamespace(N=N, bonds=model.bonds), S, *args).tocsc()
    full = np.linalg.eigvalsh(ed2d.cpu_ham(cl, S, *args).toarray()) if n <= 5000 else None
    idx = {int(s): i for i, s in enumerate(S)}
    img_i, img_s = np.zeros((N, n), dtype=np.int64), np.zeros((N, n))     # T_t |S_c> = img_s |S_img_i>
    for t in range(N):
        for c, s in enumerate(S):
            modes = [m for m in range(2 * N) if (int(s) >> m) & 1]
            img = [2 * int(model.perm[t][m // 2]) + m % 2 for m in modes]
            inv = sum(1 for a in range(len(img)) for b in range(a + 1, len(img)) if img[a] > img[b])
            img_i[t, c], img_s[t, c] = idx[sum(1 << q for q in img)], (-1) ** inv
        T = csc_matrix((img_s[t], (img_i[t], np.arange(n))), shape=(n, n))
        assert abs(T @ Hu - Hu @ T).max() < 1e-12, 'uniform-gauge H not translation invariant'
    out = {}
    for iK in range(N):
        chi = model.chi(iK)
        seen, cols = np.zeros(n, bool), []
        for c in range(n):                                   # one projected vector per orbit (orbits are orthogonal)
            if seen[c]:
                continue
            v = np.zeros(n, dtype=complex)
            np.add.at(v, img_i[:, c], np.conj(chi) * img_s[:, c])
            seen[img_i[:, c]] = True
            nv = np.linalg.norm(v)
            if nv > 1e-8:
                cols.append(v / nv)
        Q = np.array(cols).T if cols else np.zeros((n, 0))
        out[iK] = np.linalg.eigvalsh(Q.conj().T @ (Hu @ Q)) if cols else np.zeros(0)
    return out, full


def test():
    cases = [  # (L1, L2, bc or None, twist (units of pi) or None, tp, (tAA, tAB, tBB), U, nup, ndn)
        ((4, 0), (0, 2), (1, 1), None, 0.0, (1, 1, 1), 8.0, 3, 2),
        ((4, 0), (0, 2), None, (1 / 3, 1 / 2), -0.3, (1, 1, 1), 8.0, 2, 2),
        ((4, 0), (0, 2), (1, -1), None, 0.0, (1, 1, 1), 4.0, 4, 4),
        ((3, 0), (0, 3), None, (0.25, 0.6), -0.3, (1.0, 0.8, 0.6), 6.0, 3, 2),
        ((3, 0), (0, 3), (1, 1), None, 0.0, (1, 1, 1), 8.0, 3, 3),
        ((3, 1), (-1, 3), (1, -1), None, 0.2, (1, 1, 1), 8.0, 2, 2),
        ((6, 0), (0, 1), None, (0.4, 0.0), 0.0, (1, 1, 1), 5.0, 3, 3),
        ((2, 2), (-2, 2), (1, 1), None, -0.3, (1, 1, 1), 8.0, 4, 4),
    ]
    worst = 0.0
    for L1, L2, bc, tw, tp, (tAA, tAB, tBB), U, nup, ndn in cases:
        cl = Cluster(L1, L2, bc=bc or (1, 1), twist=None if tw is None else np.pi * np.array(tw), tp=tp)
        model = SymModel(cl, tAA, tAB, tBB)
        S = model.load()
        ref, full = _ref_spectra(model, nup, ndn, U)
        allE, dims, ncls, herm, dK = [], [], 0, 0.0, 0.0
        for iK in range(cl.N):
            sec = model.sector(nup, ndn, iK)
            M = dense(sec, U)
            herm = max(herm, np.abs(M - M.conj().T).max())
            E = np.linalg.eigvalsh((M + M.conj().T) / 2)
            assert len(E) == len(ref[iK]), (cl.name(), iK, len(E), len(ref[iK]))
            dK = max(dK, np.abs(E - ref[iK]).max() if len(E) else 0.0)
            allE.append(E)
            dims.append(sec.dim)
            ncls = max(ncls, sec.ncls)
        allE = np.sort(np.concatenate(allE))
        dfull = np.abs(allE - full).max() if full is not None else np.nan
        worst = max(worst, dK, herm, 0.0 if full is None else dfull)
        print(f'{cl.name():40s} t={tAA:g},{tAB:g},{tBB:g} U={U:g} ({nup},{ndn}): dims {dims}, classes {ncls}, '
              f'|M-M^+| {herm:.1e}, per-K vs projector {dK:.1e}, union vs full {dfull:.1e}', flush=True)
    print(f'worst deviation {worst:.1e}')
    assert worst < 1e-9
    print('all symmetric-sector tests passed')


# ---------------------------------------------------------------- spectra
def run(model, U, nup, ndn=None, kinds=('c', 'q', 'e', 'd'), m=200, ks_m=None, ks_p=None, log=print, gtol=1e-8):
    """Spectra of the fields at the requested k (indices into cl.ks, original gauge), keys as ed2d.run with the
    plane-wave seed 'exp'. Ground state: lowest over all momenta; momenta within gtol of E0 are averaged with equal
    weights. N_up != N_dn: spin average as in ed2d.run."""
    cl, N = model.cl, model.N
    model.load()
    ndn = nup if ndn is None else ndn
    spins = (0,) if nup == ndn else (0, 1)
    sm, sp, closed = cl.shells(nup)
    ks_m = sm if ks_m is None else ks_m
    ks_p = sp if ks_p is None else ks_p
    t0 = time.time()
    out = dict(N=N, A=cl.A, bc=np.array(cl.bc), theta=cl.theta, twisted=cl.twisted, sites=cl.sites, ks=cl.ks,
               pattern='None', beta=0.0, tp=cl.tp, nup=nup, ndn=ndn, eps=cl.eps, tAA=model.tAA, tAB=model.tAB,
               tBB=model.tBB, U=U, nsig=nup, n=(nup + ndn) / N, closed=closed, ks_m=np.array(ks_m),
               ks_p=np.array(ks_p), kinds=np.array(kinds), spin0=False, sym=True, Ks=model.Ks, kappa=model.kappa)
    shift = {(0, 'm'): (-1, 0), (0, 'p'): (1, 0), (1, 'm'): (0, -1), (1, 'p'): (0, 1)}
    for side in ('p', 'm'):
        Es = []
        for sp_ in spins:
            a, b = nup + shift[(sp_, side)][0], ndn + shift[(sp_, side)][1]
            if not (0 <= a <= N and 0 <= b <= N):
                continue
            EK = [lanczos_gs(model.sector(a, b, iK), U, want=False)[0] for iK in range(N)]
            model.drop_sectors()
            Es.append(min(EK))
            log(f'  sector {side} spin {sp_} ({a},{b}) E0={min(EK):.10f} at K index {int(np.argmin(EK))} '
                f'({time.time() - t0:.1f}s)')
        if Es:
            out[f'E0_{side}'] = min(Es)
    EK, gaps = [], []
    for iK in range(N):
        E, _, info = lanczos_gs(model.sector(nup, ndn, iK), U, want=False)
        EK.append(E)
        gaps.append(info['ritz_gap'])
    model.drop_sectors()
    EK = np.array(EK)
    E0 = EK.min()
    deg = [int(i) for i in np.nonzero(EK - E0 < gtol * max(1.0, abs(E0)))[0]]
    others = np.delete(EK, deg)
    gap = min([g for g in np.array(gaps)[deg]] + ([others.min() - E0] if len(others) else []))
    out.update(E0=E0, sector_E0=EK, gs_K=np.array(deg), ritz_gap=gap)
    out['mu'] = (out['E0_p'] - out['E0_m']) / 2
    log(f'  ground ({nup},{ndn}) E0={E0:.10f} at K {[np.round(model.Ks[i] / np.pi, 4).tolist() for i in deg]} '
        f'(orig {[model.K_orig(i, nup + ndn).tolist() for i in deg]})pi, gap {gap:.2e}, mu={out["mu"]:.6f} '
        f'({time.time() - t0:.1f}s)')
    acc = {}
    resid = 0.0
    for iK in deg:
        E, psi, info = lanczos_gs(model.sector(nup, ndn, iK), U)
        resid = max(resid, info['resid'])
        for s, ks, add in (('m', ks_m, False), ('p', ks_p, True)):
            for ik in ks:
                coef = model.seed(ik, add)
                for kind in kinds:
                    for sp_ in spins:
                        _, tgt, v = field_seed(model, iK, psi, kind, coef, add, sp_, nup, ndn)
                        P, W = cfrac(tgt, v, U, m)
                        del v
                        acc.setdefault((s, ik, kind), []).append((P, W / (len(spins) * len(deg))))
                log(f'  ground K index {iK}: side {s} k={np.round(cl.ks[ik] / np.pi, 3)}pi done ({time.time() - t0:.1f}s)')
        del psi
        model.drop_sectors()
    out['resid'] = resid
    for (s, ik, kind), lst in acc.items():
        out[f'P_{s}_{ik}_{kind}_exp'] = np.concatenate([p for p, _ in lst])
        out[f'W_{s}_{ik}_{kind}_exp'] = np.concatenate([w for _, w in lst])
    return out


def test_fields():
    """Symmetric vs full-basis GPU code (ed2d.run): total weight, first moment and the lowest live pole of each field at
    the first removal and addition momenta, for non-degenerate ground states."""
    cases = [  # (L1, L2, bc, twist (pi), tp, (tAA, tAB, tBB), U, nsig)
        ((2, 0), (0, 3), (1, 1), None, 0.0, (1.0, 0.6, 0.3), 5.0, 3),
        ((3, 0), (0, 3), (1, 1), None, 0.0, (1.0, 1.0, 1.0), 8.0, 4),
        ((2, 2), (2, -2), (-1, -1), None, 0.0, (1.0, 0.7, 1.4), 6.0, 4),
        ((3, 0), (0, 3), None, (0.23, 0.61), 0.0, (1.0, 0.5, 0.2), 8.0, 4),
        ((3, 1), (-1, 3), None, (0.71, 0.17), -0.3, (1.0, 1.3, 0.8), 3.0, 5),
        ((4, 0), (0, 2), None, (1 / 3, 1 / 2), -0.3, (1.0, 1.0, 1.0), 8.0, 3),
    ]                                    # (chains excluded: the y-neighbour of a site is itself)
    kinds = ('c', 'q', 'e', 'd', 'xo', 'xs', 'e+xo', 'sf', 'q+xo+sf')
    worst = 0.0
    for L1, L2, bc, tw, tp, (a, b, c), U, ns in cases:
        cl = Cluster(L1, L2, bc=bc or (1, 1), twist=None if tw is None else np.pi * np.array(tw), tp=tp)
        sm, sp, _ = cl.shells(ns)
        ks_m, ks_p = sm[:2], sp[:2]
        rs = run(SymModel(cl, a, b, c), U, ns, kinds=kinds, ks_m=ks_m, ks_p=ks_p, log=lambda s: None)
        rf = ed2d.run(cl, a, b, c, U, ns, kinds=kinds, ks_m=ks_m, ks_p=ks_p, log=lambda s: None)
        dE = abs(float(rs['E0']) - float(rf['E0']))
        dmu = abs(float(rs['mu']) - float(rf['mu']))
        print(f'{cl.name()} t=({a},{b},{c}) U={U} nsig={ns}: E0 {float(rs["E0"]):.10f} (diff {dE:.1e}), mu diff {dmu:.1e}, '
              f'ground K {rs["gs_K"].tolist()}, gap {float(rs["ritz_gap"]):.2e}', flush=True)
        worst = max(worst, dE, dmu)
        if len(rs['gs_K']) > 1 or float(rs['ritz_gap']) < 1e-6:
            print('  degenerate ground state: spectra not compared')
            continue
        dev = 0.0
        for side, ks in (('m', ks_m), ('p', ks_p)):
            for ik in ks:
                for kd in kinds:
                    Ps, Ws = rs[f'P_{side}_{ik}_{kd}_exp'], rs[f'W_{side}_{ik}_{kd}_exp']
                    keys = [t for t in ('cos', 'sin', 'exp') if f'P_{side}_{ik}_{kd}_{t}' in rf]
                    Pf = np.concatenate([rf[f'P_{side}_{ik}_{kd}_{t}'] for t in keys])
                    Wf = np.concatenate([rf[f'W_{side}_{ik}_{kd}_{t}'] for t in keys])
                    d0 = abs(Ws.sum() - Wf.sum())
                    d1 = abs((Ws * Ps).sum() - (Wf * Pf).sum())
                    live = Pf[Wf > 1e-6]
                    dl = 0.0
                    if live.size:
                        e = live.min()
                        dl = abs(Ws[np.abs(Ps - e) < 1e-7].sum() - Wf[np.abs(Pf - e) < 1e-7].sum())
                    dev = max(dev, d0, d1, dl)
        worst = max(worst, dev)
        print(f'  {len(kinds)} fields x {len(ks_m) + len(ks_p)} momenta: max |M0|, |M1|, lowest-pole weight deviation {dev:.1e}',
              flush=True)
    print(f'worst deviation {worst:.1e}')
    assert worst < 1e-8
    print('all symmetric field tests passed')


def test_degenerate():
    """Full-basis ed2d.run with its momentum check against the momentum-sector run, for ground states degenerate across
    momenta (both average the degenerate momenta with equal weights) and for single-momentum ones: E0, mu, the ground
    momenta (original gauge) and M0, M1 of every field at the first removal and addition momenta. The full-basis run
    without the split (split=False, the arbitrary Lanczos mixture) is shown for comparison."""
    cases = [  # (L1, L2, bc, twist (pi), tp, U, nup, ndn)
        ((2, 2), (2, -2), (-1, -1), None, 0.0, 6.0, 3, 3),      # three single momenta (0,0), (0,pi), (pi,0)
        ((3, 0), (0, 3), (1, 1), None, 0.0, 8.0, 4, 3),         # two +-K pairs related by C4; N_up != N_dn
        ((3, 1), (-1, 3), (1, 1), None, 0.0, 8.0, 4, 4),        # (0,0) and two +-K pairs
        ((4, 0), (0, 2), (1, 1), None, 0.0, 8.0, 3, 2),         # one +-K pair: a real state holds both equally
        ((4, 0), (0, 2), None, (1 / 3, 1 / 2), -0.3, 8.0, 3, 3),  # twisted, single momentum
    ]
    worst = 0.0
    for L1, L2, bc, tw, tp, U, nup, ndn in cases:
        cl = Cluster(L1, L2, bc=bc or (1, 1), twist=None if tw is None else np.pi * np.array(tw), tp=tp)
        sm, sp, _ = cl.shells(nup)
        ks_m, ks_p = sm[:2], sp[:2]
        kinds = ('c', 'q', 'e', 'd', 'xo', 'e+xo') + (('sf',) if nup == ndn else ())
        model = SymModel(cl)
        rs = run(model, U, nup, ndn, kinds=kinds, ks_m=ks_m, ks_p=ks_p, log=lambda s: None)
        rf = ed2d.run(cl, 1.0, 1.0, 1.0, U, nup, ndn=ndn, kinds=kinds, ks_m=ks_m, ks_p=ks_p, log=lambda s: None)
        r0 = ed2d.run(cl, 1.0, 1.0, 1.0, U, nup, ndn=ndn, kinds=kinds, ks_m=ks_m, ks_p=ks_p, log=lambda s: None, split=False)
        Ksym = sorted(tuple(model.K_orig(i, nup + ndn).tolist()) for i in rs['gs_K'])
        Kful = sorted(tuple(np.round(np.mod(p / np.pi + 1e-9, 2) - 1e-9, 4).tolist()) for p in rf['gs_P'][rf['gs_wclass'] > 0])
        dev = {'split': 0.0, 'nosplit': 0.0}
        for side, ks in (('m', ks_m), ('p', ks_p)):
            for ik in ks:
                for kd in kinds:
                    Ps, Ws = rs[f'P_{side}_{ik}_{kd}_exp'], rs[f'W_{side}_{ik}_{kd}_exp']
                    for lab, rf_ in (('split', rf), ('nosplit', r0)):
                        keys = [t for t in ('cos', 'sin', 'exp') if f'P_{side}_{ik}_{kd}_{t}' in rf_]
                        Pf = np.concatenate([rf_[f'P_{side}_{ik}_{kd}_{t}'] for t in keys])
                        Wf = np.concatenate([rf_[f'W_{side}_{ik}_{kd}_{t}'] for t in keys])
                        dev[lab] = max(dev[lab], abs(Ws.sum() - Wf.sum()), abs((Ws * Ps).sum() - (Wf * Pf).sum()))
        dE = max(abs(float(rs['E0']) - float(rf['E0'])), abs(float(rs['mu']) - float(rf['mu'])))
        ok = Ksym == Kful
        worst = max(worst, dE, dev['split'], 0.0 if ok else 1.0)
        print(f'{cl.name()} U={U:g} ({nup},{ndn}): ground momenta sym {Ksym} full {Kful} ({"match" if ok else "MISMATCH"}), '
              f'{int(rf["gs_nclass"])} class(es); E0/mu diff {dE:.1e}; M0/M1 deviation split {dev["split"]:.1e}, '
              f'unsplit {dev["nosplit"]:.1e}', flush=True)
    print(f'worst deviation {worst:.1e}')
    assert worst < 1e-8
    print('all degenerate-ground-state tests passed')


def compare(a):
    """Symmetric vs full-basis run on one cluster (all k with --fullk): E0, mu and the composition of the pole nearest
    the Fermi level at every k (omega, Z_c, Z_q, rho), with timings."""
    cl = make_cluster(a)
    sm, sp, _ = cl.shells(a.nup)
    if a.fullk:
        sm = sp = list(range(cl.N))
    kinds = tuple(a.kinds)
    t0 = time.time()
    rs = run(SymModel(cl, a.tAA, a.tAB, a.tBB), a.U, a.nup, a.ndn, kinds=kinds, m=a.m, ks_m=sm, ks_p=sp,
             log=lambda s: None)
    ts = time.time() - t0
    t0 = time.time()
    rf = ed2d.run(cl, a.tAA, a.tAB, a.tBB, a.U, a.nup, kinds=kinds, m=a.m, ks_m=sm, ks_p=sp, ndn=a.ndn,
                  log=lambda s: None)
    tf = time.time() - t0
    print(f'{cl.name()} ({a.nup},{a.ndn}) U={a.U:g}: E0 sym {float(rs["E0"]):.10f} full {float(rf["E0"]):.10f}; '
          f'mu diff {abs(float(rs["mu"]) - float(rf["mu"])):.1e}; ground K {rs["gs_K"].tolist()}, gap '
          f'{float(rs["ritz_gap"]):.2e}; time sym {ts:.0f}s full {tf:.0f}s', flush=True)
    worst = {}
    for side, ks in (('m', sm), ('p', sp)):
        for ik in ks:
            cs, cf = ed2d.composition(rs, side, ik), ed2d.composition(rf, side, ik)
            if cs is None or cf is None:
                if (cs is None) != (cf is None):
                    print(f'  {side} k index {ik}: composition missing in one run')
                continue
            for key in ('omega', 'Zc', 'Zq', 'Ze', 'Zd', 'rho'):
                if key in cs and key in cf:
                    worst[key] = max(worst.get(key, 0.0), abs(cs[key] - cf[key]))
    print('  max deviation over k: ' + ', '.join(f'{k} {v:.1e}' for k, v in worst.items()), flush=True)


# ---------------------------------------------------------------- ground states and timing
def make_cluster(a):
    return Cluster(tuple(a.L1), tuple(a.L2), bc=tuple(a.bc),
                   twist=None if a.twist is None else np.pi * np.array(a.twist), tp=a.tp)


def gs(a):
    cl = make_cluster(a)
    model = SymModel(cl, a.tAA, a.tAB, a.tBB)
    S = model.load()
    ne = a.nup + a.ndn
    ks = range(cl.N) if a.ks is None else a.ks
    from math import comb
    print(f'{cl.name()} N={cl.N} ({a.nup},{a.ndn}) U={a.U:g} full dim {comb(cl.N, a.nup) * comb(cl.N, a.ndn):.4g}', flush=True)
    res = []
    for iK in ks:
        t0 = time.time()
        sec = model.sector(a.nup, a.ndn, iK)
        tb = time.time() - t0
        E, info = lanczos_E(sec, a.U, tol=a.tol)
        res.append((E[0], iK))
        print(f'  K={np.round(model.Ks[iK] / np.pi, 4)}pi (orig {model.K_orig(iK, ne)}pi) dim {sec.dim:.4g} '
              f'reps {sec.nrep} classes {sec.ncls}: E0 {E[0]:.10f} E1 {E[1] if len(E) > 1 else np.nan:.6f} '
              f'iters {info["iters"]} (basis {tb:.1f}s, Lanczos {info.get("time", 0):.1f}s)', flush=True)
        del sec
    Emin, iKmin = min(res)
    print(f'  ground: E0 {Emin:.10f} at K={np.round(model.Ks[iKmin] / np.pi, 4)}pi (orig {model.K_orig(iKmin, ne)}pi)')
    if a.full:
        G = ed2d._G()
        G.set_model(cl.N, *cl.coeffs(a.tAA, a.tAB, a.tBB))
        t0 = time.time()
        E, _, info = ed2d.lanczos_gs(G.Sector(a.nup, a.ndn), a.U, want=False, tol=a.tol)
        print(f'  full basis: E0 {E:.10f} ({info["iters"]} iters, {time.time() - t0:.1f}s); difference {Emin - E:.2e}')


def bench(a):
    cl = make_cluster(a)
    model = SymModel(cl, a.tAA, a.tAB, a.tBB)
    S = model.load()
    iK = 0 if a.ks is None else a.ks[0]
    t0 = time.time()
    sec = model.sector(a.nup, a.ndn, iK)
    tb = time.time() - t0
    x, y = S.DVec(2 * sec.dim), S.DVec(2 * sec.dim)
    x.random(1)
    S.hmul(sec, x, y, a.U)
    S.synchronize()
    t0 = time.time()
    for _ in range(a.reps):
        S.hmul(sec, x, y, a.U)
    S.synchronize()
    ts = (time.time() - t0) / a.reps
    print(f'{cl.name()} ({a.nup},{a.ndn}) K={np.round(model.Ks[iK] / np.pi, 4)}pi: dim {sec.dim:.4g} '
          f'(basis {tb:.1f}s), H|x> {ts:.3f}s = {ts / sec.dim * 1e9:.2f} ns/state; GPU free {S.mem_info()[0] / 2**30:.1f} GiB')
    del x, y, sec
    if a.full:
        G = ed2d._G()
        G.set_model(cl.N, *cl.coeffs(a.tAA, a.tAB, a.tBB))
        fs = G.Sector(a.nup, a.ndn)
        n = fs.dim * G.scalar_doubles()
        x, y = G.DVec(n), G.DVec(n)
        x.random(1)
        G.hmul(fs, x, y, a.U)
        G.synchronize()
        t0 = time.time()
        for _ in range(a.reps):
            G.hmul(fs, x, y, a.U)
        G.synchronize()
        tf = (time.time() - t0) / a.reps
        print(f'  full basis: dim {fs.dim:.4g}, H|x> {tf:.3f}s = {tf / fs.dim * 1e9:.2f} ns/state; '
              f'symmetric/full time per H|x> {ts / tf:.3f}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=('test', 'test_fields', 'test_degenerate', 'gs', 'bench', 'run', 'compare'))
    p.add_argument('--L1', type=int, nargs=2, default=(4, 0))
    p.add_argument('--L2', type=int, nargs=2, default=(0, 4))
    p.add_argument('--bc', type=int, nargs=2, default=(1, 1))
    p.add_argument('--twist', type=float, nargs=2, default=None, help='units of pi')
    p.add_argument('--tp', type=float, default=0.0)
    p.add_argument('--tAA', type=float, default=1.0)
    p.add_argument('--tAB', type=float, default=1.0)
    p.add_argument('--tBB', type=float, default=1.0)
    p.add_argument('--U', type=float, default=8.0)
    p.add_argument('--nup', type=int, default=5)
    p.add_argument('--ndn', type=int, default=5)
    p.add_argument('--ks', type=int, nargs='+', default=None, help='momentum indices (default all)')
    p.add_argument('--tol', type=float, default=1e-10)
    p.add_argument('--reps', type=int, default=5)
    p.add_argument('--full', action='store_true', help='also run the full-basis code (ed2d_gpu) for comparison')
    p.add_argument('--kinds', nargs='+', default=['c', 'q', 'e', 'd'], help='fields (ed2d FIELDS names or + sums)')
    p.add_argument('--m', type=int, default=200)
    p.add_argument('--fullk', action='store_true', help='removal and addition at every k (default: U = 0 shells)')
    p.add_argument('--kidx', type=int, nargs='+', default=None, help='explicit k indices (cl.ks) for both sides')
    p.add_argument('--out', default='results/ed2d_sym')
    a = p.parse_args()
    {'test': lambda: test(), 'test_fields': lambda: test_fields(), 'test_degenerate': lambda: test_degenerate(), 'gs': lambda: gs(a), 'bench': lambda: bench(a),
     'run': lambda: run_cli(a), 'compare': lambda: compare(a)}[a.cmd]()


def run_cli(a):
    cl = make_cluster(a)
    model = SymModel(cl, a.tAA, a.tAB, a.tBB)
    sm, sp, closed = cl.shells(a.nup)
    if a.fullk:
        sm = sp = list(range(cl.N))
    if a.kidx is not None:
        sm = sp = a.kidx
    print(f'{cl.name()} N={cl.N} ({a.nup},{a.ndn}) t=({a.tAA},{a.tAB},{a.tBB}) U={a.U} [momentum sectors]', flush=True)
    r = run(model, a.U, a.nup, a.ndn, kinds=tuple(a.kinds), m=a.m, ks_m=sm, ks_p=sp, log=lambda s: print(s, flush=True))
    os.makedirs(a.out, exist_ok=True)
    nt = f'n{a.nup}' if a.ndn == a.nup else f'n{a.nup}_{a.ndn}'
    fn = os.path.join(a.out, f'{cl.name()}_tAA{a.tAA:g}_tAB{a.tAB:g}_tBB{a.tBB:g}_U{a.U:g}_{nt}.npz')
    np.savez_compressed(fn, **r)
    for side in ('m', 'p'):
        for ik in r[f'ks_{side}']:
            c = ed2d.composition(r, side, ik)
            if c is None:
                continue
            print(f'  {side} k={np.round(cl.ks[ik] / np.pi, 3)}pi omega={c["omega"]:+.4f} Zc={c["Zc"]:.4f} '
                  f'Zq={c["Zq"]:.4f} C={c["C"]:+.4f} rho={c.get("rho", np.nan):+.4f}')
    print(f'  saved {fn}', flush=True)


if __name__ == '__main__':
    main()
