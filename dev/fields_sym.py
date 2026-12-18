"""Momentum-sector ports of dev/pole_fields.py and dev/closure_fields.py (translation-symmetric basis, ed2d_sym).

Same fields, Lanczos chains, pole operators, resolvents and npz layout as the full-basis drivers, which this module reuses
unchanged (side_chain, chain, kpsi, resolvents, overlaps, run_k, analyze); only the field images and the sectors differ:

  * every field is a monomial O_j = F_1 F_2 ... F_n on the sites j and m = j + d (c, c^dag, n factors), applied in one
    pass as sum_j coef_j O_j by ed2d_sym.apply_mono (O^dag for the addition image);
  * uniform twist gauge (python/ed2d_sym.py): c_R = e^{i kappa.R} c~_{R mod cluster}, so a field with net charge q_j at
    the electron site and q_m at r_j + d carries coef_j = phi_j e^{i kappa.(q_j r_j + q_m (r_j + d))}, a plane wave
    that maps the ground momentum K0 onto K0 - (k - kappa) (removal) and K0 + (k - kappa) (addition);
  * the sectors (N - 1), N, (N + 1) of pole_fields' Ops are the momentum sectors reached from K0 at the current k.

S, B, M1, G are gauge and basis invariant, so the output can be analyzed with the original analyze() and compared
entry by entry with a full-basis run. The ground state is the lowest over all K; a degenerate ground momentum is an
error unless --allow-degenerate (then the first K is used, like an arbitrary state of the full-basis code).

GPU access is blocked inside the Claude Code sandbox; run outside it.
  python dev/fields_sym.py test
  python dev/fields_sym.py closure --L1 4 2 --L2 -1 4 --bc 1 -1 --tp 0 --U 8 --nsig 8 --krylov 10 [--ks ...] --out DIR
  python dev/fields_sym.py pole --L1 4 2 --L2 -1 4 --bc 1 -1 --U 8 --nsig 8 [--kw] [--krylov L] --out DIR
  python dev/fields_sym.py statics --L1 4 0 --L2 0 4 --twist 0.3333 0.3333 --nsig 7 [--fields nn] --out DIR
  python dev/fields_sym.py test_statics
  python dev/fields_sym.py compare SYM.npz FULL.npz    # vs a full-basis closure_fields run (common k)
  (analyze with dev/closure_fields.py analyze / dev/pole_fields.py analyze)
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import closure_fields as cf  # noqa: E402  (imports ed2d with the compiled-module folder first on sys.path)
import pole_fields as pf  # noqa: E402
_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.environ.get('ED2D_GPU_DIR', os.path.join(REPO, 'cuda_ed')))
import ed2d_sym  # noqa: E402  compiled module (cached here: python/ed2d_sym.py has the same name)
assert hasattr(ed2d_sym, 'apply_mono'), f'{ed2d_sym.__file__} is not the compiled module (or predates apply_mono)'

_spec = importlib.util.spec_from_file_location(
    'ed2d_sym_driver', os.path.join(REPO, 'python', 'ed2d_sym.py'))
sd = importlib.util.module_from_spec(_spec)                          # python/ed2d_sym.py (the .so has the same name)
_spec.loader.exec_module(sd)
Cluster = cf.Cluster

# ---------------------------------------------------------------- fields as monomials
C, CD, NN = 0, 1, 2                                                  # factor types
J, M = 0, 1                                                          # roles: electron site j, m = j + d


def f(typ, role, spin):
    return typ | spin << 2 | role << 3


# Removal operators O (spin-up electron removed), F_1 leftmost. W: dev/pole_fields.py, W5: dev/closure_fields.py.
MONO = {
    'c': [f(C, J, 0)],
    'd': [f(C, J, 0), f(NN, J, 1)],
    'nu': [f(C, J, 0), f(NN, M, 0)],
    'nd': [f(C, J, 0), f(NN, M, 1)],
    'sf': [f(C, J, 1), f(CD, M, 1), f(C, M, 0)],                         # c_{j,dn} S^-_m
    'pr': [f(CD, M, 1), f(C, J, 0), f(C, J, 1)],                         # c^dag_{m,dn} c_{j,up} c_{j,dn}
    'dnu': [f(NN, M, 0), f(C, J, 0), f(NN, J, 1)],
    'dnd': [f(NN, M, 1), f(C, J, 0), f(NN, J, 1)],
    'ddb': [f(NN, M, 1), f(NN, M, 0), f(C, J, 0), f(NN, J, 1)],
    'cdb': [f(NN, M, 1), f(C, J, 0), f(NN, M, 0)],
    'dsf': [f(NN, J, 0), f(C, J, 1), f(CD, M, 1), f(C, M, 0)],           # n_{j,up} c_{j,dn} S^-_m
    'dpr': [f(NN, M, 0), f(CD, M, 1), f(C, J, 0), f(C, J, 1)],           # n_{m,up} c^dag_{m,dn} c_{j,up} c_{j,dn}
}


def adjoint(fac):
    return [x ^ 1 if (x & 3) < 2 else x for x in reversed(fac)]


def charges(fac):
    """Net annihilated charge (#c - #c^dag) on the roles j and m."""
    q = [0, 0]
    for x in fac:
        if (x & 3) < 2:
            q[(x >> 3) & 1] += 1 if (x & 3) == C else -1
    return q


class SymOps:
    """pole_fields.Ops on momentum sectors: sec(a, b) is the sector of particle numbers (a, b) at the momentum reached
    from the ground momentum K0 by the current k (set_k)."""

    def __init__(self, model, U, nu, nd):
        self.model, self.cl, self.U, self.nu, self.nd = model, model.cl, U, nu, nd
        self.G = sd._S()
        self.K0, self.Kmap = None, {}

    def sec(self, a, b):
        return self.model.sector(a, b, self.Kmap[(a, b)])

    def vec(self, s):
        v = self.G.DVec(2 * self.sec(*s).dim)
        v.zero()
        return v

    def coef(self, phi, fac, d=(0, 0)):
        qj, qm = charges(fac)
        r = self.cl.sites
        return phi * np.exp(1j * (qj * r + qm * (r + np.asarray(d, dtype=float))) @ self.model.kappa)

    def set_k(self, phi):
        nu, nd, mdl = self.nu, self.nd, self.model
        c = self.coef(phi, MONO['c'])
        KR, KA = mdl.target(self.K0, c), mdl.target(self.K0, np.conj(c))
        self.Kmap = {(nu, nd): self.K0, (nu - 1, nd): KR, (nu + 1, nd): KA}
        keep = {(a, b, K) for (a, b), K in self.Kmap.items()}
        mdl._secs = {k: v for k, v in mdl._secs.items() if k in keep}   # free the sectors of the previous k

    def mono(self, psi, phi, t, d=(0, 0), nb=None):
        """(O psi, O^dag psi) for the field type t at offset d (nb: the site map j -> j + d)."""
        nu, nd = self.nu, self.nd
        fac = MONO[t]
        out = []
        for ops_fac, s, cc in ((fac, (nu - 1, nd), False), (adjoint(fac), (nu + 1, nd), True)):
            c = self.coef(phi, fac, d)
            c = np.conj(c) if cc else c
            if self.model.target(self.K0, c) != self.Kmap[s]:
                raise RuntimeError(f'field {t} {d}: target momentum differs from that of the electron')
            y = self.vec(s)
            self.G.apply_mono(self.sec(nu, nd), self.sec(*s), psi, y, np.ascontiguousarray(c, dtype=complex), ops_fac,
                              None if nb is None else np.ascontiguousarray(nb, dtype=np.int32))
            out.append(y)
        return out[0], out[1]


def build_v0(ops, psi, phi):
    return list(ops.mono(psi, phi, 'c'))


def build_field(ops, psi, phi, lab, offs):
    t, d = lab
    if t == 'cR':                                                    # removal part of the electron: image (c psi, 0)
        uR, _ = ops.mono(psi, phi, 'c')
        return uR, ops.vec((ops.nu + 1, ops.nd))
    if t in ('c', 'd'):
        return ops.mono(psi, phi, t)
    _, m, _ = next(o for o in offs if o[0] == d)
    return ops.mono(psi, phi, t, d, m)


# the full-basis drivers call these through their module globals
_NAMES = ((pf, 'build_v0'), (pf, 'build_field'), (cf, 'build_v0'), (cf, 'build_field'), (cf, 'build_any'))
_ORIG = [getattr(mod, n) for mod, n in _NAMES]
_SYM = [build_v0, build_field, build_v0, build_field, build_field]


def _use(builders):
    for (mod, n), fn in zip(_NAMES, builders):
        setattr(mod, n, fn)


_use(_SYM)


# ---------------------------------------------------------------- ground state and runs
def ground(model, U, nu, nd, log, allow_degenerate=False, gtol=1e-8):
    """Lowest state over all K: E0, psi (DVec), K0, mu, gap, sector energies."""
    N = model.N
    t0 = time.time()
    E = {}
    for a, b in ((nu - 1, nd), (nu + 1, nd)):
        E[(a, b)] = min(sd.lanczos_gs(model.sector(a, b, iK), U, want=False)[0] for iK in range(N))
        model.drop_sectors()
    EK, gaps = [], []
    for iK in range(N):
        e, _, info = sd.lanczos_gs(model.sector(nu, nd, iK), U, want=False)
        EK.append(e)
        gaps.append(info['ritz_gap'])
    model.drop_sectors()
    EK = np.array(EK)
    K0 = int(np.argmin(EK))
    deg = np.nonzero(EK - EK[K0] < gtol * max(1.0, abs(EK[K0])))[0]
    if len(deg) > 1 and not allow_degenerate:
        raise RuntimeError(f'ground momenta {deg.tolist()} degenerate (E0 {EK[K0]:.10f}); --allow-degenerate to use K {K0}')
    E0, psi, info = sd.lanczos_gs(model.sector(nu, nd, K0), U)
    others = np.delete(EK, [K0])
    gap = min(info['ritz_gap'], others.min() - E0) if len(others) else info['ritz_gap']
    mu = (E[(nu + 1, nd)] - E[(nu - 1, nd)]) / 2
    log(f'  ground ({nu},{nd}) E0={E0:.10f} at K {np.round(model.Ks[K0] / np.pi, 4).tolist()} (orig '
        f'{model.K_orig(K0, nu + nd).tolist()})pi gap={gap:.2e} mu={mu:.6f} resid {info["resid"]:.1e} '
        f'({time.time() - t0:.1f}s)')
    return E0, psi, K0, mu, gap, EK


def nn_fields(cl, offs):
    """c, d and the two-site composites nu, nd, sf, pr (pole_fields) and cdb (closure_fields) on the four nearest
    neighbors only (22 fields, plus the 16 KW images run_k adds): the basis of the dark-fermion test
    (dev/dark_fermion_content.py), without chain vectors."""
    j0 = 0
    nn = {cl.reduce(cl.sites[j0] + np.array(e))[0] for e in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    ds = [d for d, m, _ in offs if m[j0] in nn]
    assert len(ds) == len(nn), (ds, nn)
    return [('c', (0, 0)), ('d', (0, 0))] + [(t, d) for d in ds for t in pf.TYPES + ('cdb',)]


def statics_k(ops, psi, E0, mu, phi, labs, offs, a, log):
    """Electron chains and the static matrices S = <{a, b^+}>, M1 = <{[a, H], b^+}> of the fields (no resolvents, no
    pole vectors): the input of a Mori projection onto the fields. S and M1 come from the same complex64-rounded field
    vectors, as in closure_fields.run_k."""
    t0 = time.time()
    nu, nd = ops.nu, ops.nd
    sides = (((nu - 1, nd), -1), ((nu + 1, nd), 1))
    ch = []
    for (sec, sgn), x in zip(sides, build_v0(ops, psi, phi)):
        al, be, n2, _ = pf.side_chain(ops, sec, x, E0, sgn, a.m)
        ch.append((al, be, n2))
    nR = ops.sec(nu - 1, nd).dim
    D = nR + ops.sec(nu + 1, nd).dim
    nf = len(labs)
    X = np.empty((nf, D), dtype=np.complex64)
    for i, lab in enumerate(labs):
        uR, uA = build_field(ops, psi, phi, lab, offs)
        X[i] = np.concatenate([pf.host(uR), pf.host(uA)])
        del uR, uA
    t1 = time.time()
    S = cf.overlaps(X, X, nR)
    M1 = np.zeros((nf, nf), dtype=complex)
    for lo in range(0, nf, a.nb):
        cols = list(range(lo, min(lo + a.nb, nf)))
        P = np.array([pf.kpsi(ops, X[b].astype(np.complex128), E0) for b in cols])
        M1[:, cols] = cf.overlaps(X, P, nR)
        del P
    del X
    log(f'    fields {nf}: build {t1 - t0:.0f}s, S and M1 {time.time() - t1:.0f}s; '
        f'|M1 - M1^+|/|M1| {np.abs(M1 - M1.conj().T).max() / np.abs(M1).max():.1e}')
    return dict(chains=ch, S=S, M1=M1)


def run(cl, U, nu, nd, a, mode='closure', log=print):
    """As closure_fields.run (mode 'closure') or pole_fields.run (mode 'pole'), in momentum sectors. Mode 'statics':
    the electron chains and S, M1 of all two-site fields (W + W5, or the nearest-neighbor set with --fields nn)."""
    model = sd.SymModel(cl)
    model.load()
    ops = SymOps(model, U, nu, nd)
    E0, psi, K0, mu, gap, EK = ground(model, U, nu, nd, log, getattr(a, 'allow_degenerate', False))
    ops.K0 = K0
    offs = pf.offsets(cl)
    if mode == 'statics':
        labs = nn_fields(cl, offs) if getattr(a, 'fields', 'all') == 'nn' else cf.all_fields(cl)
        extra = []
    elif mode == 'closure' and getattr(a, 'fields', 'all') == 'nn':
        labs = nn_fields(cl, offs)
        extra = [f'kw:{i}:0' for i in pf.kw_sources(labs)]                # closure_fields.run_k always adds KW
    elif mode == 'closure':
        labs = cf.all_fields(cl)
        extra = [f'kw:{i}:0' for i in pf.kw_sources(labs)] + [f'kr:{n}:0' for n in range(3, a.krylov + 1)]
    else:
        labs = pf.field_list(cl)
        extra = (([f'kw:{i}:0' for i in pf.kw_sources(labs)] if a.kw else [])
                 + [f'kr:{n}:0' for n in range(3, a.krylov + 1)])
    if getattr(a, 'split', False) and mode == 'closure':
        labs = labs + [('cR', (0, 0))]                                # extra field c_R; KW/chain rows follow as before
    out = dict(N=cl.N, sites=cl.sites, ks=cl.ks, eps=cl.eps, theta=cl.theta, tp=cl.tp, U=U, nup=nu, ndn=nd, E0=E0, mu=mu,
               ritz_gap=gap, labs=np.array([f'{t}:{d[0]}:{d[1]}' for t, d in labs] + extra), sym=True, Ks=model.Ks,
               kappa=model.kappa, gs_K=K0, sector_E0=EK)
    if mode == 'closure':
        out['w0s'] = np.array(a.w0s)
    ks = list(range(cl.N)) if a.ks is None else list(a.ks)
    out['kidx'] = np.array(ks)
    for ik in ks:
        phi = np.exp(-1j * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
        ops.set_k(phi)
        log(f'  k={np.round(cl.ks[ik] / np.pi, 3)}pi: sectors R {ops.sec(nu - 1, nd).dim}, A {ops.sec(nu + 1, nd).dim}')
        r = {'closure': cf.run_k, 'pole': pf.run_k, 'statics': statics_k}[mode](ops, psi, E0, mu, phi, labs, offs, a, log)
        for side, (al, be, n2) in zip('mp', r['chains']):
            out[f'al_{side}_{ik}'], out[f'be_{side}_{ik}'], out[f'n2_{side}_{ik}'] = al, be, n2
        if mode == 'statics':
            out[f'S_{ik}'], out[f'M1_{ik}'] = r['S'], r['M1']
            if getattr(a, 'save_each', None):
                a.save_each(out)
            continue
        for key in (('S', 'G', 'M1', 'B', 'dg') if mode == 'closure' else ('S', 'B')):
            out[f'{key}_{ik}'] = r[key]
        for key in ('s', 'R', 'share', 'lam', 'V2', 'ds50', 'dR50', 'g', 'norm', 'rayleigh', 'resid'):
            out[f'pole_{key}_{ik}'] = np.array([p[key] for p in r['poles']])
        pf.save_phi_keys(out, ik, r['poles'])
        if getattr(a, 'save_each', None):
            a.save_each(out)
    del psi
    return out


# ---------------------------------------------------------------- tests
def _full_closure(cl, U, nu, nd, a):
    """Full-basis closure_fields.run with the original field builders."""
    _use(_ORIG)
    try:
        return cf.run(cl, U, nu, nd, a, log=lambda s: None)
    finally:
        _use(_SYM)


def deviations(rs, rf, nchain=10):
    """Symmetric (rs) vs full-basis (rf) closure_fields results at their common k: E0, mu, first chain steps, pole
    energies, Psi residual (rs), relative max deviation of S, B, M1, G, pole content in W and W2+KW+l, l2 content (rs),
    relative deviation of lam_prop in W and W2+KW+l at every w0."""
    dev = dict(E0=abs(float(rs['E0']) - float(rf['E0'])), mu=abs(float(rs['mu']) - float(rf['mu'])))
    ks = [ik for ik in rs['kidx'] if f'G_{ik}' in rs and f'G_{ik}' in rf]
    for ik in ks:
        for side in 'mp':
            n = min(len(rs[f'al_{side}_{ik}']), len(rf[f'al_{side}_{ik}']), nchain)
            dev['chain'] = max(dev.get('chain', 0), np.abs(rs[f'al_{side}_{ik}'][:n] - rf[f'al_{side}_{ik}'][:n]).max(),
                               np.abs(rs[f'be_{side}_{ik}'][:n - 1] - rf[f'be_{side}_{ik}'][:n - 1]).max())
        if len(rs[f'pole_s_{ik}']) != len(rf[f'pole_s_{ik}']):
            dev['npoles'] = dev.get('npoles', 0) + 1
            continue
        dev['s'] = max(dev.get('s', 0), np.abs(rs[f'pole_s_{ik}'] - rf[f'pole_s_{ik}']).max(initial=0))
        dev['resid'] = max(dev.get('resid', 0), rs[f'pole_resid_{ik}'].max(initial=0))
        for key in ('S', 'B', 'M1', 'G'):
            x, y = rs[f'{key}_{ik}'], rf[f'{key}_{ik}']
            dev[key] = max(dev.get(key, 0), np.abs(x - y).max() / np.abs(y).max())
        Bs = cf.bases(rs['labs'])
        npol = len(rs[f'pole_s_{ik}'])
        for b in ('W', 'W2+KW+l'):
            cs, cfu = cf.content(rs[f'S_{ik}'], rs[f'B_{ik}'], Bs[b]), cf.content(rf[f'S_{ik}'], rf[f'B_{ik}'], Bs[b])
            dev['content'] = max(dev.get('content', 0), np.abs(cs - cfu).max(initial=0))
        if npol:
            dev['l2'] = max(dev.get('l2', 0), abs(cf.content(rs[f'S_{ik}'], rs[f'B_{ik}'], Bs['W'])[npol] - 1))
        for iw, w0 in enumerate(np.asarray(rs['w0s'], dtype=float)):
            for b in ('W', 'W2+KW+l'):
                ms = cf.closure(rs[f'S_{ik}'], rs[f'M1_{ik}'], rs[f'G_{ik}'][iw], 1j * w0 + float(rs['mu']),
                                float(rs['mu']), w0, Bs[b], 1e-8)
                mf = cf.closure(rf[f'S_{ik}'], rf[f'M1_{ik}'], rf[f'G_{ik}'][iw], 1j * w0 + float(rf['mu']),
                                float(rf['mu']), w0, Bs[b], 1e-8)
                dev['lam_prop'] = max(dev.get('lam_prop', 0), abs(ms['prop'] - mf['prop']) / abs(mf['prop']))
    dev['nk'] = len(ks)
    return dev


def test():
    """Small twisted clusters, symmetric vs full basis (closure_fields.run): E0, mu, the electron chains, pole energies
    and residuals, and S, B, M1, G of all fields (W + W5 + KW + chain vectors) at every k. Fields are stored as
    complex64 in both runs, so matrix entries agree to ~1e-7 relative; poles and the first chain steps to ~1e-12 (small
    sectors lose orthogonality later). Then the pole_fields mode (W + KW + chain vectors) on the first cluster."""

    class A:
        m, mres, tol, w0s, w0p, share, emax, maxpoles, nacc, nb, krylov, c64 = 300, 300, 1e-10, [0.1, 0.3], 0.3, 0.15, \
            5.0, 3, 2, 3, 5, False
        ks, save_each, allow_degenerate, kw = None, None, False, False
    worst = {}
    for L1, L2, tw, tp, nu, nd in (((4, 0), (0, 2), (1 / 3, 1 / 2), -0.3, 3, 3),
                                   ((3, 0), (0, 3), (0.25, 0.6), -0.3, 4, 4),
                                   ((3, 1), (-1, 3), (0.71, 0.17), 0.0, 4, 4)):
        cl = Cluster(L1, L2, twist=np.pi * np.array(tw), tp=tp)
        t0 = time.time()
        rs = run(cl, 8.0, nu, nd, A, 'closure', log=lambda s: None)
        ts = time.time() - t0
        t0 = time.time()
        rf = _full_closure(cl, 8.0, nu, nd, A)
        tf = time.time() - t0
        dev = deviations(rs, rf)
        print(f'{cl.name()} ({nu},{nd}) N={cl.N}, ground K {int(rs["gs_K"])}, {len(rs["labs"])} fields: time sym {ts:.0f}s '
              f'full {tf:.0f}s; deviations ' + ', '.join(f'{k} {v:.1e}' for k, v in dev.items()), flush=True)
        for k, v in dev.items():
            worst[k] = max(worst.get(k, 0), v)
    print('worst: ' + ', '.join(f'{k} {v:.1e}' for k, v in worst.items()))

    class P:
        m, w0, share, emax, maxpoles, nacc, krylov, kw, ks, allow_degenerate = 300, 0.3, 0.15, 5.0, 3, 2, 5, True, None, False
    cl = Cluster((4, 0), (0, 2), twist=np.pi * np.array((1 / 3, 1 / 2)), tp=-0.3)
    rs = run(cl, 8.0, 3, 3, P, 'pole', log=lambda s: None)
    _use(_ORIG)
    try:
        rf = pf.run(cl, 8.0, 3, 3, P, log=lambda s: None)
    finally:
        _use(_SYM)
    dev = {}
    for ik in rs['kidx']:
        for key in ('S', 'B'):
            dev[key] = max(dev.get(key, 0), np.abs(rs[f'{key}_{ik}'] - rf[f'{key}_{ik}']).max() / np.abs(rf[f'{key}_{ik}']).max())
        dev['s'] = max(dev.get('s', 0), np.abs(rs[f'pole_s_{ik}'] - rf[f'pole_s_{ik}']).max(initial=0))
        sub = pf.subsets(rs['labs'])
        for name, Cm in sub.items():
            dev['content'] = max(dev.get('content', 0), np.abs(pf.content(rs[f'S_{ik}'], rs[f'B_{ik}'], Cm)[0]
                                                              - pf.content(rf[f'S_{ik}'], rf[f'B_{ik}'], Cm)[0]).max())
    print(f'pole_fields mode, {cl.name()} (3,3), {len(rs["labs"])} fields: deviations '
          + ', '.join(f'{k} {v:.1e}' for k, v in dev.items()))


def test_statics():
    """Mode 'statics' against mode 'closure' (both momentum sectors) on small twisted clusters: chains, S and M1 of the
    common fields (closure adds KW and chain vectors after them), and the Mori projection of G_cc onto all fields
    (first chain coefficients from the projected measure equal the exact ones)."""

    class A:
        m, mres, tol, w0s, w0p, share, emax, maxpoles, nacc, nb, krylov, c64 = 300, 300, 1e-10, [0.3], 0.3, 0.15, \
            5.0, 3, 2, 3, 3, False
        ks, save_each, allow_degenerate, kw, fields = None, None, False, False, 'all'
    for L1, L2, tw, tp, nu, nd in (((4, 0), (0, 2), (1 / 3, 1 / 2), -0.3, 3, 3),
                                   ((3, 0), (0, 3), (0.25, 0.6), -0.3, 4, 4)):
        cl = Cluster(L1, L2, twist=np.pi * np.array(tw), tp=tp)
        t0 = time.time()
        rs = run(cl, 8.0, nu, nd, A, 'statics', log=lambda s: None)
        ts = time.time() - t0
        rc = run(cl, 8.0, nu, nd, A, 'closure', log=lambda s: None)
        nf = len(rs['labs'])
        assert list(rs['labs']) == list(rc['labs'][:nf])
        dev = {}
        for ik in rs['kidx']:
            for key in ('S', 'M1'):
                x, y = rs[f'{key}_{ik}'], rc[f'{key}_{ik}'][:nf, :nf]
                dev[key] = max(dev.get(key, 0), np.abs(x - y).max() / np.abs(y).max())
            for side in 'mp':
                dev['chain'] = max(dev.get('chain', 0), np.abs(rs[f'al_{side}_{ik}'][:10] - rc[f'al_{side}_{ik}'][:10]).max())
            # projected moments: <c|K^n|c> for n = 0, 1 must equal the chain's (c is field 0)
            S, M1 = rs[f'S_{ik}'], rs[f'M1_{ik}']
            n2 = [float(rs[f'n2_{s}_{ik}']) for s in 'mp']
            m1 = sum(n * float(rs[f'al_{s}_{ik}'][0]) for n, s in zip(n2, 'mp'))
            dev['Scc'] = max(dev.get('Scc', 0), abs(S[0, 0].real - sum(n2)))
            dev['Mcc'] = max(dev.get('Mcc', 0), abs(M1[0, 0].real - m1))
        print(f'{cl.name()} ({nu},{nd}) {nf} fields, statics {ts:.0f}s; deviations ' + ', '.join(f'{k} {v:.1e}' for k, v in dev.items()),
              flush=True)


# ---------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['test', 'test_statics', 'closure', 'pole', 'statics', 'compare'])
    p.add_argument('files', nargs='*', help='compare: SYM.npz FULL.npz')
    p.add_argument('--L1', type=int, nargs=2, default=[4, 0])
    p.add_argument('--L2', type=int, nargs=2, default=[0, 4])
    p.add_argument('--bc', type=int, nargs=2, default=None, help='boundary signs (instead of --twist)')
    p.add_argument('--twist', type=float, nargs=2, default=None, help='boundary twist in units of pi')
    p.add_argument('--tp', type=float, default=-0.3)
    p.add_argument('--U', type=float, default=8.0)
    p.add_argument('--nsig', type=int, default=7)
    p.add_argument('--ndn', type=int, default=None)
    p.add_argument('--ks', type=int, nargs='+', default=None)
    p.add_argument('--m', type=int, default=400, help='Lanczos steps per sector (electron chain)')
    p.add_argument('--mres', type=int, default=600, help='closure: max Lanczos steps per resolvent column')
    p.add_argument('--tol', type=float, default=1e-9, help='closure: resolvent convergence (relative change / 10 steps)')
    p.add_argument('--w0s', type=float, nargs='+', default=[0.1, 0.2, 0.3])
    p.add_argument('--w0p', type=float, default=0.3, help='closure: w0 of the pole selection')
    p.add_argument('--w0', type=float, default=0.3, help='pole: w0 of the pole selection')
    p.add_argument('--share', type=float, default=0.15)
    p.add_argument('--emax', type=float, default=1.5)
    p.add_argument('--maxpoles', type=int, default=3)
    p.add_argument('--nacc', type=int, default=3)
    p.add_argument('--nb', type=int, default=4, help='closure: resolvent columns per host product')
    p.add_argument('--c64', action='store_true', help='closure: resolvent columns as complex64 on the host')
    p.add_argument('--krylov', type=int, default=None, help='chain vectors l_3..l_L (default 10 closure, 0 pole)')
    p.add_argument('--kw', action='store_true', help='pole: also store [H, .] of every two-site composite')
    p.add_argument('--phi', action='store_true', help='pole: also build phi, the strongest Sigma_q~ pole above and below mu')
    p.add_argument('--allow-degenerate', action='store_true')
    p.add_argument('--fields', choices=['all', 'nn'], default='all',
                   help='closure: all two-site fields + KW + chain (default) or the 22 nearest-neighbor fields + their KW; '
                        'statics: all two-site fields (W + W5) or the 22 nearest-neighbor fields')
    p.add_argument('--split', action='store_true',
                   help='closure: add c_R, the removal part of the electron (image (c psi, 0)); span{c, c_R} holds the '
                        'split electron for any ground-state spin')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    if a.mode == 'test':
        test()
        return
    if a.mode == 'test_statics':
        test_statics()
        return
    if a.mode == 'compare':
        rs, rf = dict(np.load(a.files[0])), dict(np.load(a.files[1]))
        print(', '.join(f'{k} {v:.1e}' if k != 'nk' else f'{k} {v}' for k, v in deviations(rs, rf).items()))
        return
    if a.krylov is None:
        a.krylov = 10 if a.mode == 'closure' and a.fields == 'all' else 0
    tw = None if a.twist is None else np.pi * np.array(a.twist)
    cl = Cluster(tuple(a.L1), tuple(a.L2), bc=tuple(a.bc) if a.bc else (1, 1), twist=tw, tp=a.tp)
    nd = a.nsig if a.ndn is None else a.ndn
    print(f'{cl.name()} N={cl.N} ({a.nsig},{nd}) U={a.U} tp={a.tp} [momentum sectors, {a.mode}]', flush=True)
    outdir = a.out or f'results/{a.mode}_fields_sym' + ('_nn' if a.fields == 'nn' else '')
    os.makedirs(outdir, exist_ok=True)
    nt = f'n{a.nsig}' if nd == a.nsig else f'n{a.nsig}_{nd}'
    tag = ('' if a.ks is None else '_k' + '-'.join(str(k) for k in a.ks)) + ('_split' if a.split else '')
    fn = os.path.join(outdir, f'{cl.name()}_U{a.U:g}_{nt}{tag}.npz')
    a.save_each = lambda r: np.savez_compressed(fn, **r)
    r = run(cl, a.U, a.nsig, nd, a, a.mode, log=lambda s: print(s, flush=True))
    np.savez_compressed(fn, **r)
    print(f'  saved {fn}', flush=True)


if __name__ == '__main__':
    main()
