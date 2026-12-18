"""Closure lam_n/lam_c and pole content for the complete two-site operator basis, + KW and chain vectors (GPU).

Field basis (spin-up removal, Bloch phase phi_j at the electron site j, m = j + d for every offset d != 0):
  W  (dev/pole_fields.py, three-fermion): c, d = c_up n_dn; nu_d = c_{j,up} n_{m,up}, nd_d = c_{j,up} n_{m,dn},
     sf_d = c_{j,dn} S^-_m, pr_d = c^dag_{m,dn} c_{j,up} c_{j,dn} (Bloch phase at the pair site j)
  W5 (new, five- and seven-fermion): dnu_d = d_j n_{m,up}, dnd_d = d_j n_{m,dn}, cdb_d = c_{j,up} n_{m,up} n_{m,dn},
     ddb_d = d_j n_{m,up} n_{m,dn}, dsf_d = c_{j,dn} n_{j,up} S^-_m, dpr_d = c^dag_{m,dn} n_{m,up} c_{j,up} c_{j,dn}
  W + W5 is the complete set of two-site operators that remove a spin-up electron: per ordered pair (j, m) the site-j
  factor is one of {c_up, d}, {c_dn, c_dn n_up} (x S^-_m) or {pair} (x {c^dag_dn, c^dag_dn n_up} at m), and the
  site-m factor is any of 1, n_up, n_dn, n_up n_dn.
  KW = [H, .] of the three-fermion two-site composites (as pole_fields --kw); l_3 .. l_L = the electron's chain vectors.

Closure (hidden-fermion-ed/python/analyze_closure.py, here for large bases): for each field b and each w0 the resolvent
column (z - K)^{-1} b at z = i w0 + mu is built by a two-pass Lanczos on each side; one host product gives

  G_ab(z) = <a_R|(z - K_R)^{-1}|b_R> + conj <a_A|(z* - K_A)^{-1}|b_A>,   M1_ab = <a_R|K_R|b_R> + conj <a_A|K_A|b_A>,
  S_ab = <a_R|b_R> + conj <a_A|b_A>,     K_R = E0 - H (removal),  K_A = H - E0 (addition)

(operator metric of pole_fields.op_metric). Fields are stored as complex64; S, M1 and G all come from the same rounded
vectors (in double), so they describe one exactly represented basis. Any linear combination of stored fields (chi_Q, r_Q,
q_s, momentum-resolved composites) is available in the analysis, since S, M1, G are sesquilinear.
Pole content: the pole operators Psi_j of the selected low-energy Sigma_c poles (as in pole_fields.py) and their overlaps B.
Real-hopping twists (e.g. (1, 1)) run in complex mode.

GPU access is blocked inside the Claude Code sandbox; run outside it.
  python dev/closure_fields.py test
  python dev/closure_fields.py run --L1 4 0 --L2 0 4 --twist 0.3333 1 --tp -0.3 --U 8 --nsig 5 --krylov 10 [--ks ...] --out DIR
  python dev/closure_fields.py analyze results/closure_fields/*.npz [--cut 1e-8] [--out FILE]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
import ed2d  # noqa: E402

_init = ed2d.Cluster.__init__


def _init_cplx(self, *args, **kw):                                  # complex mode for real-hopping twists
    _init(self, *args, **kw)
    if not self.cplx:
        self.cplx = True
        self.bonds = [(i, j, complex(s)) for i, j, s in self.bonds]


ed2d.Cluster.__init__ = _init_cplx

from pole_fields import (Ops, build_field, build_v0, chain, field_list, gpoles, host, kpsi, kw_sources,  # noqa: E402
                         offsets, select, side_chain, tri)

Cluster, _G, lanczos_gs = ed2d.Cluster, ed2d._G, ed2d.lanczos_gs
T5 = ('dnu', 'dnd', 'cdb', 'ddb', 'dsf', 'dpr')


# ---------------------------------------------------------------- fields

def all_fields(cl):
    labs = field_list(cl)
    for d, _, _ in offsets(cl):
        labs += [(t, d) for t in T5]
    return labs


def dens(ops, sec, x, site, spin):
    """n_{site, spin} x (= c^dag c at one site) as a new vector of sector sec."""
    N = ops.cl.N
    e = np.zeros(N)
    e[site] = 1.0
    mid = (sec[0] - 1, sec[1]) if spin == 0 else (sec[0], sec[1] - 1)
    if mid[0] < 0 or mid[1] < 0:
        return ops.vec(sec)
    t = ops.op(sec, mid, x, e, False, spin)
    y = ops.op(mid, sec, t, e, True, spin)
    del t
    return y


def build_field5(ops, psi, phi, lab, offs):
    """(O psi, O^dag psi) for a five-/seven-fermion two-site field (T5), built site by site."""
    G, N = ops.G, ops.cl.N
    nu, nd = ops.nu, ops.nd
    s0, R, A = (nu, nd), (nu - 1, nd), (nu + 1, nd)
    t, d = lab
    _, m, wind = next(o for o in offs if o[0] == d)
    tw = np.exp(1j * wind @ ops.cl.theta)
    uR, uA = ops.vec(R), ops.vec(A)
    for j in range(N):
        e = np.zeros(N, dtype=complex)
        e[j] = phi[j]
        ec = np.conj(e)
        mm = int(m[j])
        if t in ('dnu', 'dnd', 'ddb'):                               # d_j x (densities at m)
            xr = ops.op(s0, R, psi, e, False, 0, 3)                 # c_{j,up} n_{j,dn} psi
            xa = ops.op(s0, A, psi, ec, True, 0, 3)                 # n_{j,dn} c^dag_{j,up} psi
            dl = {'dnu': (0,), 'dnd': (1,), 'ddb': (0, 1)}[t]
        elif t == 'cdb':                                            # c_{j,up} n_{m,up} n_{m,dn}
            xr = ops.op(s0, R, psi, e, False, 0, 3, m, True)        # c_{j,up} n_{m,up} psi (only j has weight)
            xa = ops.op(s0, A, psi, ec, True, 0, 3, m, True)
            dl = (1,)
        elif t == 'dsf':                                            # n_{j,up} c_{j,dn} S^-_m
            xr = ops.op(s0, R, psi, e, False, 0, 4, m)
            xa = ops.op(s0, A, psi, ec, True, 0, 4, m)
            dl = ('j',)
        else:                                                       # dpr: n_{m,up} c^dag_{m,dn} c_{j,up} c_{j,dn}
            ej = np.zeros(N)
            ej[j] = 1.0
            f = np.zeros(N, dtype=complex)
            f[mm] = phi[j] / tw[j]
            t1 = ops.op(s0, (nu, nd - 1), psi, ej, False, 1)
            t2 = ops.op((nu, nd - 1), (nu - 1, nd - 1), t1, ej, False, 0)
            del t1
            xr = ops.op((nu - 1, nd - 1), R, t2, f, True, 1)
            del t2
            t1 = ops.op(s0, (nu, nd - 1), psi, np.conj(f), False, 1)
            t2 = ops.op((nu, nd - 1), (nu + 1, nd - 1), t1, ej, True, 0)
            del t1
            xa = ops.op((nu + 1, nd - 1), A, t2, ej, True, 1)
            del t2
            dl = (0,)
        for spin in dl:
            site, sp = (j, 0) if spin == 'j' else (mm, spin)
            xr, xa = dens(ops, R, xr, site, sp), dens(ops, A, xa, site, sp)
        G.axpy(uR, 1.0, xr)
        G.axpy(uA, 1.0, xa)
        del xr, xa
    return uR, uA


def build_any(ops, psi, phi, lab, offs):
    return build_field5(ops, psi, phi, lab, offs) if lab[0] in T5 else build_field(ops, psi, phi, lab, offs)


# ---------------------------------------------------------------- resolvents

def resolvent_coefs(ops, sec, x_host, E0, sgn, zs, m, tol):
    """Pass 1: Lanczos of K_side from x; coefficients y_z with (z - K)^{-1} x = sum_n y_n v_n for every z in zs. Stops
    when every <x|(z - K)^{-1}|x> changes by < tol (relative) over 10 steps."""
    G, U = ops.G, ops.U
    S = ops.sec(*sec)
    v = ops.vec(sec)
    v.from_numpy(np.ascontiguousarray(x_host).view(np.float64))
    n2 = G.dot(v, v)
    if n2 <= 1e-300:
        return None, 0.0, 0, 0.0
    G.scale(v, 1 / np.sqrt(n2))
    vp, w = G.DVec(v.n), G.DVec(v.n)
    al, be = [], []
    g_old, dg = None, np.inf

    def gz(k):
        T = tri(np.array(al[:k]), np.array(be[:k - 1]))
        e1 = np.zeros(k)
        e1[0] = 1.0
        return np.array([np.linalg.solve(z * np.eye(k) - T, e1)[0] for z in zs])
    for it in range(m):
        G.hmul(S, v, w, U, -E0)
        if sgn < 0:
            G.scale(w, -1.0)
        if it:
            G.axpy(w, -be[-1], vp)
        a = G.dot(w, v)
        G.axpy(w, -a, v)
        al.append(a)
        b = np.sqrt(max(G.dot(w, w), 0.0))
        if (it + 1) % 10 == 0 or b < 1e-10 or it == m - 1:
            g = gz(len(al))
            if g_old is not None:
                dg = float(np.max(np.abs(g - g_old) / np.abs(g)))
            g_old = g
            if dg < tol or b < 1e-10:
                break
        if b < 1e-10 or it == m - 1:
            break
        be.append(b)
        vp, v, w = v, w, vp
        G.scale(v, 1 / b)
    del vp, v, w
    k = len(al)
    T = tri(np.array(al), np.array(be[:k - 1]))
    e1 = np.zeros(k)
    e1[0] = 1.0
    ys = [np.sqrt(n2) * np.linalg.solve(z * np.eye(k) - T, e1) for z in zs]
    return ys, n2, k, dg


def apply_resolvents(ops, sec, x_host, E0, sgn, zs, m, tol):
    """[(z - K_side)^{-1} x for z in zs] on the host (complex128) by two-pass Lanczos."""
    ys, n2, k, dg = resolvent_coefs(ops, sec, x_host, E0, sgn, zs, m, tol)
    if ys is None:
        return [np.zeros(len(x_host), dtype=complex) for _ in zs], 0, 0.0
    v = ops.vec(sec)
    v.from_numpy(np.ascontiguousarray(x_host).view(np.float64))
    acc = [c for y in ys for c in (y.real, y.imag)]
    al2, _, _, out = side_chain(ops, sec, v, E0, sgn, k, acc_c=acc)
    assert len(al2) == k, 'pass 2 chain length changed'
    return [out[2 * i] + 1j * out[2 * i + 1] for i in range(len(zs))], k, dg


def overlaps(X, P, nR, ch=1 << 15, nthreads=None):
    """B_aj = <x_a|p_j> on the removal part + conj <x_a|p_j> on the addition part (operator metric), in double.
    Cache-sized column chunks on a thread pool (the complex64 -> complex128 casts stay in cache; one pass over X runs at
    memory bandwidth instead of single-thread cast speed)."""
    from concurrent.futures import ThreadPoolExecutor
    nt = nthreads or int(os.environ.get('OMP_NUM_THREADS', '8'))
    tasks = [(s, min(s + ch, hi), cj) for lo, hi, cj in ((0, nR, False), (nR, X.shape[1], True)) for s in range(lo, hi, ch)]

    def work(i0):
        B = np.zeros((len(X), len(P)), dtype=complex)
        for s, e, cj in tasks[i0::nt]:
            dB = X[:, s:e].astype(np.complex128).conj() @ P[:, s:e].astype(np.complex128).T
            B += dB.conj() if cj else dB
        return B
    try:
        from threadpoolctl import threadpool_limits
        lim = threadpool_limits(1)
    except ImportError:
        lim = None
    try:
        with ThreadPoolExecutor(nt) as ex:
            return sum(ex.map(work, range(nt)))
    finally:
        if lim is not None:
            lim.unregister() if hasattr(lim, 'unregister') else lim.restore_original_limits()


# ---------------------------------------------------------------- pole operators (as pole_fields.run_k)

def pole_vectors(ops, psi, E0, mu, phi, ch, a):
    from analyze_sigpole import sigma_poles
    nu, nd = ops.nu, ops.nd
    sides = (((nu - 1, nd), -1), ((nu + 1, nd), 1))
    P, W = gpoles(ch, mu)
    keep = select(P, W, a.w0p, a.share, a.emax, a.maxpoles)
    Pc, Wc = gpoles(ch, mu, n=max(len(c[0]) for c in ch) - 50)
    sc, Rc = sigma_poles(Pc, Wc)
    for p in keep:
        j = int(np.argmin(np.abs(sc - p['s'])))
        p['ds50'], p['dR50'] = abs(sc[j] - p['s']), abs(Rc[j] - p['R'])
    phis = [[] for _ in keep]
    for (sec, sgn), (al, be, n2) in zip(sides, ch):
        T = tri(al, be)
        e1 = np.zeros(len(al))
        e1[0] = 1.0
        coefs = [np.sqrt(n2) * np.linalg.solve((p['s'] + mu) * np.eye(len(al)) - T, e1) for p in keep]
        for i in range(0, len(coefs), a.nacc):
            x = build_v0(ops, psi, phi)[0 if sgn < 0 else 1]
            al2, _, _, out = side_chain(ops, sec, x, E0, sgn, len(al), acc_c=coefs[i:i + a.nacc])
            assert len(al2) == len(al) and np.allclose(al2, al, atol=1e-8 * max(1, np.abs(al).max())), 'chain changed'
            for jj, o in enumerate(out):
                phis[i + jj].append(o)
    l0 = np.concatenate([host(x) for x in build_v0(ops, psi, phi)])
    nR = ops.sec(nu - 1, nd).dim

    def opdot(x, y):
        return np.vdot(x[:nR], y[:nR]) + np.conj(np.vdot(x[nR:], y[nR:]))
    l00 = opdot(l0, l0).real
    vecs = []
    for p, ph in zip(keep, phis):
        v = np.concatenate(ph)
        g = opdot(l0, v) / l00
        p['g'] = float(abs(g) / np.sqrt(opdot(v, v).real))
        v = v - g * l0
        p['norm'] = float(np.sqrt(opdot(v, v).real))
        v /= p['norm']
        kv = kpsi(ops, v, E0)
        kv = kv - l0 * opdot(l0, kv) / l00
        p['rayleigh'] = float(opdot(v, kv).real) - mu
        p['resid'] = float(np.sqrt(opdot(kv - (p['s'] + mu) * v, kv - (p['s'] + mu) * v).real))
        vecs.append(v)
    vecs += chain(ops, psi, phi, E0, 3, acc_y=[np.array([0.0, 1.0])])[3]   # exact second link l_2 (content 1)
    return keep, np.array(vecs)


# ---------------------------------------------------------------- run

def run_k(ops, psi, E0, mu, phi, labs, offs, a, log):
    t0 = time.time()
    nu, nd = ops.nu, ops.nd
    sides = (((nu - 1, nd), -1), ((nu + 1, nd), 1))
    ch = []
    for (sec, sgn), x in zip(sides, build_v0(ops, psi, phi)):
        al, be, n2, _ = side_chain(ops, sec, x, E0, sgn, a.m)
        ch.append((al, be, n2))
    keep, PV = pole_vectors(ops, psi, E0, mu, phi, ch, a)
    nR = ops.sec(nu - 1, nd).dim
    D = nR + ops.sec(nu + 1, nd).dim
    kwi = kw_sources(labs)
    ns = list(range(3, a.krylov + 1))
    nf = len(labs) + len(kwi) + len(ns)
    X = np.empty((nf, D), dtype=np.complex64)
    row = {i: len(labs) + j for j, i in enumerate(kwi)}
    for i, lab in enumerate(labs):
        uR, uA = build_any(ops, psi, phi, lab, offs)
        x = np.concatenate([host(uR), host(uA)])
        del uR, uA
        X[i] = x
        if i in row:
            X[row[i]] = kpsi(ops, x, E0)
        del x
    for i in range(0, len(ns), a.nacc if ns else 1):
        ys = [np.eye(n)[n - 1] for n in ns[i:i + a.nacc]]
        for j, v in enumerate(chain(ops, psi, phi, E0, ns[i:i + a.nacc][-1] + 1, acc_y=ys)[3]):
            X[len(labs) + len(kwi) + i + j] = v
    t1 = time.time()
    S = overlaps(X, X, nR)
    B = overlaps(X, PV, nR)
    del PV
    zs = [1j * w + mu for w in a.w0s]
    nz = len(zs)
    Gm = np.zeros((nz, nf, nf), dtype=complex)
    M1 = np.zeros((nf, nf), dtype=complex)
    steps, worst = [], 0.0
    for lo in range(0, nf, a.nb):
        cols = list(range(lo, min(lo + a.nb, nf)))
        P = np.empty(((nz + 1) * len(cols), D), dtype=np.complex64 if a.c64 else complex)
        for j, b in enumerate(cols):
            xb = X[b].astype(np.complex128)
            rR, kR, dR = apply_resolvents(ops, sides[0][0], xb[:nR], E0, -1, zs, a.mres, a.tol)
            rA, kA, dA = apply_resolvents(ops, sides[1][0], xb[nR:], E0, 1, [np.conj(z) for z in zs], a.mres, a.tol)
            for iz in range(nz):
                P[iz * len(cols) + j] = np.concatenate([rR[iz], rA[iz]])
            P[nz * len(cols) + j] = kpsi(ops, xb, E0)
            del rR, rA, xb
            steps += [kR, kA]
            worst = max(worst, dR, dA)
        O = overlaps(X, P, nR)
        for iz in range(nz):
            Gm[iz][:, cols] = O[:, iz * len(cols):(iz + 1) * len(cols)]
        M1[:, cols] = O[:, nz * len(cols):]
        del P, O
    del X
    log(f'    {len(keep)} poles (s ' + ' '.join(f'{p["s"]:+.3f}' for p in keep) + '; resid '
        + ' '.join(f'{p["resid"]:.1e}' for p in keep) + f'); fields {nf}: build {t1 - t0:.0f}s, resolvents '
        f'{time.time() - t1:.0f}s; Lanczos steps {min(steps)}-{max(steps)} (mean {np.mean(steps):.0f}); max relative '
        f'change over 10 steps {worst:.1e}; |M1 - M1^+|/|M1| {np.abs(M1 - M1.conj().T).max() / np.abs(M1).max():.1e}')
    return dict(chains=ch, S=S, G=Gm, M1=M1, B=B, dg=worst, poles=keep)


def run(cl, U, nu, nd, a, log=print):
    G = _G()
    G.set_model(cl.N, *cl.coeffs(1.0, 1.0, 1.0))
    ops = Ops(cl, U, nu, nd)
    t0 = time.time()
    E0, psi, info = lanczos_gs(ops.sec(nu, nd), U)
    Em = lanczos_gs(ops.sec(nu - 1, nd), U, want=False)[0]
    Ep = lanczos_gs(ops.sec(nu + 1, nd), U, want=False)[0]
    mu = (Ep - Em) / 2
    log(f'  ground ({nu},{nd}) E0={E0:.10f} ritz_gap={info["ritz_gap"]:.2e} mu={mu:.6f} ({time.time() - t0:.1f}s)')
    offs = offsets(cl)
    labs = all_fields(cl)
    out = dict(N=cl.N, sites=cl.sites, ks=cl.ks, eps=cl.eps, theta=cl.theta, tp=cl.tp, U=U, nup=nu, ndn=nd, E0=E0, mu=mu,
               w0s=np.array(a.w0s), ritz_gap=info['ritz_gap'],
               labs=np.array([f'{t}:{d[0]}:{d[1]}' for t, d in labs] + [f'kw:{i}:0' for i in kw_sources(labs)]
                             + [f'kr:{n}:0' for n in range(3, a.krylov + 1)]))
    ks = list(range(cl.N)) if a.ks is None else list(a.ks)
    out['kidx'] = np.array(ks)
    for ik in ks:
        phi = np.exp(-1j * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
        log(f'  k={np.round(cl.ks[ik] / np.pi, 3)}pi')
        r = run_k(ops, psi, E0, mu, phi, labs, offs, a, log)
        for side, (al, be, n2) in zip('mp', r['chains']):
            out[f'al_{side}_{ik}'], out[f'be_{side}_{ik}'], out[f'n2_{side}_{ik}'] = al, be, n2
        for key in ('S', 'G', 'M1', 'B', 'dg'):
            out[f'{key}_{ik}'] = r[key]
        for key in ('s', 'R', 'share', 'lam', 'V2', 'ds50', 'dR50', 'g', 'norm', 'rayleigh', 'resid'):
            out[f'pole_{key}_{ik}'] = np.array([p[key] for p in r['poles']])
        if a.save_each:                                             # partial results after every k
            a.save_each(out)
    del psi
    return out


# ---------------------------------------------------------------- analysis

def bases(labs):
    labs = list(labs)
    t = [s.split(':')[0] for s in labs]
    W = [i for i, x in enumerate(t) if x in ('c', 'd', 'nu', 'nd', 'sf', 'pr')]
    W5 = [i for i, x in enumerate(t) if x in T5]
    kw = [i for i, x in enumerate(t) if x == 'kw']
    kr = [i for i, x in enumerate(t) if x == 'kr']
    return {'c': [0], 'c,d': [0, 1], 'W': W, 'W+KW': W + kw, 'W2': W + W5, 'W2+KW': W + W5 + kw,
            'W2+KW+l': W + W5 + kw + kr}


def frame(S, M1, idx, cut):
    S, M1 = S[np.ix_(idx, idx)], M1[np.ix_(idx, idx)]
    M1 = (M1 + M1.conj().T) / 2
    sv, U = np.linalg.eigh(S)
    keep = sv > cut * sv.max()
    Sih = U[:, keep] / np.sqrt(sv[keep])
    uc = Sih.conj().T @ S[:, 0]                                    # electron (idx[0]) in frame coordinates
    return Sih, Sih.conj().T @ M1 @ Sih, uc / np.linalg.norm(uc)


def closure(S, M1, Gz, z, mu, w0, idx, cut, win=1.0):
    """prop: residual slope in the direction the electron propagates into at z, a = Gr^+ u_c (exact split
    -Im G_cc = w0 |a|^2 + a^+ (-Im Sigma_n) a; = lam_c for the basis {c}); near / cmax: residual slope on the Omega_eff
    band nearest E_F / of largest electron content with |eps| < win (analyze_closure)."""
    Sih, Om, uc = frame(S, M1, idx, cut)
    Gr = Sih.conj().T @ Gz[np.ix_(idx, idx)] @ Sih
    Sn = z * np.eye(len(Om)) - Om - np.linalg.inv(Gr)
    L = -(Sn - Sn.conj().T) / 2j / w0
    ev, V = np.linalg.eigh(Om - mu * np.eye(len(Om)) + (Sn + Sn.conj().T) / 2)
    cc = np.abs(V.conj().T @ uc) ** 2
    j = int(np.argmin(np.abs(ev)))
    ok = np.abs(ev) < win
    jc = int(np.flatnonzero(ok)[np.argmax(cc[ok])]) if ok.any() else j
    av = Gr.conj().T @ uc
    lam = lambda v: float((v.conj() @ L @ v).real / (v.conj() @ v).real)  # noqa: E731
    return dict(prop=lam(av), near=lam(V[:, j]), cmax=lam(V[:, jc]), rank=int(len(Om)), n=len(idx))


def lam_c(r, ik, w0):
    from analyze_closure import sigma_c
    ch = [(r[f'al_{s}_{ik}'], r[f'be_{s}_{ik}'], float(r[f'n2_{s}_{ik}'])) for s in 'mp']
    P, W = gpoles(ch, float(r['mu']))
    return float(-sigma_c(P, W, 1j * w0)[0].imag / w0), P, W


def chain_T(r, ik):
    """Jacobi matrix of the electron's chain (combined removal + addition measure of G_c, normalized)."""
    from analyze_cf import lanczos_measure
    ch = [(r[f'al_{s}_{ik}'], r[f'be_{s}_{ik}'], float(r[f'n2_{s}_{ik}'])) for s in 'mp']
    P, W = gpoles(ch, float(r['mu']))
    a, b = lanczos_measure(P, W / W.sum())
    return a, b


def lam_krylov(a, b, n, w0):
    """lam_prop for the chain basis K_n = {l_0 .. l_{n-1}} (the optimal n-dimensional basis for G_c); n = 1 gives lam_c,
    n = 2 gives span{c, d}. The residual acts on l_{n-1} only: b_{n-1}^2 g_tail."""
    n = min(n, len(a) - 1)
    z = 1j * w0
    Tt = tri(a[n:], b[n:])
    e = np.zeros(len(Tt))
    e[0] = 1.0
    g = np.linalg.solve(z * np.eye(len(Tt)) - Tt, e)[0]
    Sig = np.zeros((n, n), dtype=complex)
    Sig[-1, -1] = b[n - 1] ** 2 * g
    Tn = tri(a[:n], b[:n - 1]) if n > 1 else np.array([[a[0]]])
    av = np.linalg.inv(z * np.eye(n) - Tn - Sig).conj().T[:, 0]
    return float(abs(av[-1]) ** 2 * b[n - 1] ** 2 * (-g.imag) / w0 / np.sum(abs(av) ** 2))


def krylov_content(a, b, s):
    """Cumulative content of the pole operator Psi = Q (s - K)^{-1} l_0 in K_n, n = 1, 2, ... (array index n - 1)."""
    e = np.zeros(len(a))
    e[0] = 1.0
    y = np.abs(np.linalg.solve(s * np.eye(len(a)) - tri(a, b), e)) ** 2
    y[0] = 0.0
    return np.cumsum(y) / y.sum()


def content(S, B, idx, cut=1e-10):
    """Content of the (unit) pole operators in span(idx): B^+ S^-1 B (pseudo-inverse with a relative cut)."""
    Ss, Bs = S[np.ix_(idx, idx)], B[idx]
    sv, U = np.linalg.eigh(Ss)
    keep = sv > cut * sv.max()
    Y = (U[:, keep] / np.sqrt(sv[keep])).conj().T @ Bs
    return np.real(np.sum(np.abs(Y) ** 2, axis=0))


def analyze(files, out=None, cut=1e-8):
    lines = ['Closure lam_n/lam_c and pole content for large field bases (dev/closure_fields.py).',
             'prop: residual slope in the direction the electron propagates into at i w0 (no band choice); near: Omega_eff '
             'band nearest E_F (paper measure for {e,d}).',
             'W: three-fermion two-site composites (pole_fields); W2 = W + five/seven-fermion two-site (complete two-site '
             'basis); KW: [H, three-fermion two-site]; l: chain vectors l_3..l_L.',
             f'S eigenvalue cut {cut:g} (relative). Checks: |G_cc - G_c(chain)|; basis c gives exactly 1.',
             'Chain reference: the electron chain K_n = {l_0..l_{n-1}} is the optimal n-dimensional basis for G_c. lam: '
             'prop / chain at n = rank of the basis; pole content: n_eq = chain length with the same content.', '']
    summ, psumm = [], []
    for fn in sorted(files):
        r = dict(np.load(fn))
        mu, w0s = float(r['mu']), [float(w) for w in r['w0s']]
        x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
        Bs = bases(r['labs'])
        names = [b for b in Bs if b != 'c']
        lines.append(f'{os.path.basename(fn)}  x={x:.3f}  ritz_gap={float(r["ritz_gap"]):.3f}')
        ks_done = [ik for ik in r['kidx'] if f'G_{ik}' in r]
        chains = {ik: chain_T(r, ik) for ik in ks_done}
        for iw, w0 in enumerate(w0s):
            lines.append(f'  w0 = {w0:g}: lam_n/lam_c, prop / chain at the same rank (rank)')
            lines.append(f'{"k/pi":>16s} {"lam_c":>7s} {"dGcc":>7s} |' + ''.join(f' {b:>19s}' for b in names))
            for ik in ks_done:
                lc, P, W = lam_c(r, ik, w0)
                Gc = (W / (1j * w0 - P)).sum()
                dG = abs(r[f'G_{ik}'][iw][0, 0] - Gc) / abs(Gc)
                k = r['ks'][ik] / np.pi
                row = f'  ({k[0]:+.2f},{k[1]:+.2f})  {lc:7.3f} {dG:7.1e} |'
                for b in names:
                    m = closure(r[f'S_{ik}'], r[f'M1_{ik}'], r[f'G_{ik}'][iw], 1j * w0 + mu, mu, w0, Bs[b], cut)
                    kr = lam_krylov(*chains[ik], m['rank'], w0)
                    row += f' {m["prop"] / lc:6.3f}/{kr / lc:6.3f} ({m["rank"]:3d})'
                    summ.append(dict(run=os.path.basename(fn), x=x, w0=w0, ik=int(ik), basis=b, lc=lc, kr=kr, **m))
                lines.append(row)
        lines.append('  pole content (else = 1 - content), cumulative bases; [n_eq]:')
        lines.append(f'{"k/pi":>16s} {"s":>6s} {"share":>5s} |' + ''.join(f' {b:>12s}' for b in names) + ' |    l2')
        for ik in ks_done:
            S, B = r[f'S_{ik}'], r[f'B_{ik}']
            npol = len(r[f'pole_s_{ik}'])
            cs = {b: content(S, B, Bs[b]) for b in names}
            k = r['ks'][ik] / np.pi
            for j in range(npol):
                cum = krylov_content(*chains[ik], r[f'pole_s_{ik}'][j] + 0.0)
                neq = {b: int(np.searchsorted(cum, cs[b][j])) + 1 for b in names}
                lines.append(f'  ({k[0]:+.2f},{k[1]:+.2f})  {r[f"pole_s_{ik}"][j]:+6.2f} {r[f"pole_share_{ik}"][j]:5.2f} |'
                             + ''.join(f' {cs[b][j]:6.3f} [{neq[b]:3d}]' for b in names) + f' | {cs["W"][npol]:.4f}')
                psumm.append(dict(run=os.path.basename(fn), x=x, share=float(r[f'pole_share_{ik}'][j]),
                                  **{f'c_{b}': cs[b][j] for b in names}, **{f'n_{b}': neq[b] for b in names}))
        lines.append('')
    lines.append('Median over the computed k of lam_n/lam_c: prop / chain at the same rank:')
    for run in sorted({s['run'] for s in summ}):
        for w0 in sorted({s['w0'] for s in summ if s['run'] == run}):
            ss = [s for s in summ if s['run'] == run and s['w0'] == w0]
            row = f'  {run[14:48]:34s} x={ss[0]["x"]:.3f} w0={w0:g} nk={len({s["ik"] for s in ss}):2d} |'
            for b in dict.fromkeys(s['basis'] for s in ss):
                v = [s for s in ss if s['basis'] == b]
                row += (f' {b} {np.median([s["prop"] / s["lc"] for s in v]):.3f}/'
                        f'{np.median([s["kr"] / s["lc"] for s in v]):.3f}')
            lines.append(row)
    lines.append('Pole content, median over poles (share >= 0.4 | < 0.4): content [n_eq]:')
    for run in sorted({s['run'] for s in psumm}):
        for lab, sel in (('dominant', lambda s: s['share'] >= 0.4), ('weak', lambda s: s['share'] < 0.4)):
            ss = [s for s in psumm if s['run'] == run and sel(s)]
            if not ss:
                continue
            bs = [k[2:] for k in ss[0] if k.startswith('c_')]
            lines.append(f'  {run[14:48]:34s} x={ss[0]["x"]:.3f} {lab:8s} n={len(ss):2d} |' + ''.join(
                f' {b} {np.median([s["c_" + b] for s in ss]):.2f} [{int(np.median([s["n_" + b] for s in ss]))}]' for b in bs))
    txt = '\n'.join(lines)
    print(txt)
    if out:
        with open(out, 'w') as fh:
            fh.write(txt + '\n')


# ---------------------------------------------------------------- tests

def test(a):
    """Small twisted clusters.
    (1) Five-/seven-fermion fields via U commutators, both images (R: [H_U, O] psi = H_U O psi - O H_U psi; A: the image
        of [H_U, O]^+ = O^+ H_U - H_U O^+): [H_U, nu] = -U dnu, [H_U, nd] = -U dnd, [H_U, sf] = -U dsf,
        [H_U, pr] = U (dpr - pr), [H_U, cdb] = -U ddb; sum rules sum_d (dnu + dnd)_d = (N - 2) d (R), (N - 1) d (A);
        sum_d cdb_d psi = c_up D psi - d psi (R) with D the double occupancy.
    (2) Full-basis run: G_cc agrees with the electron chain; basis {c} gives lam_n = lam_c at every w0; l_2 content 1;
        W + W5 has the full two-site rank."""
    G = _G()
    for L1, L2, tw, tp, nu, nd in (((4, 0), (0, 2), (1 / 3, 1 / 2), -0.3, 3, 3), ((4, 0), (0, 2), (1, 1), -0.3, 3, 3),
                                   ((3, 0), (0, 3), (0.25, 0.6), -0.3, 4, 4)):
        cl = Cluster(L1, L2, twist=np.pi * np.array(tw), tp=tp)
        U = 8.0
        G.set_model(cl.N, *cl.coeffs(1.0, 1.0, 1.0))
        ops = Ops(cl, U, nu, nd)
        E0, psi, _ = lanczos_gs(ops.sec(nu, nd), U)
        s0, R, A = (nu, nd), (nu - 1, nd), (nu + 1, nd)

        def HU(xh, sec):                                            # U * D x on the host
            v, w1, w2 = ops.vec(sec), ops.vec(sec), ops.vec(sec)
            v.from_numpy(np.ascontiguousarray(xh).view(np.float64))
            G.hmul(ops.sec(*sec), v, w1, U, 0.0)
            G.hmul(ops.sec(*sec), v, w2, 0.0, 0.0)
            return host(w1) - host(w2)
        hpsi = ops.vec(s0)
        hpsi.from_numpy(np.ascontiguousarray(HU(host(psi), s0)).view(np.float64))
        offs = offsets(cl)
        worst = {}
        ik = 1 % cl.N
        phi = np.exp(-1j * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)

        def img(t, d, p=psi):
            uR, uA = build_any(ops, p, phi, (t, d), offs)
            return host(uR), host(uA)
        sc = max(np.abs(img('d', (0, 0))[0]).max(), 1e-300)
        for d, _, _ in offs:
            for t0, rhs in (('nu', {'dnu': -1}), ('nd', {'dnd': -1}), ('sf', {'dsf': -1}), ('pr', {'dpr': 1, 'pr': -1}),
                            ('cdb', {'ddb': -1})):
                oR, oA = img(t0, d)
                hR, hA = img(t0, d, hpsi)
                lR, lA = HU(oR, R) - hR, hA - HU(oA, A)
                tR, tA = sum(c * U * img(t, d)[0] for t, c in rhs.items()), sum(c * U * img(t, d)[1] for t, c in rhs.items())
                worst[t0] = max(worst.get(t0, 0), np.abs(lR - tR).max() / sc, np.abs(lA - tA).max() / sc)
        dR, dA = img('d', (0, 0))
        sR = sum(img('dnu', d)[0] + img('dnd', d)[0] for d, _, _ in offs)
        sA = sum(img('dnu', d)[1] + img('dnd', d)[1] for d, _, _ in offs)
        n = nu + nd
        worst['sum d n'] = max(np.abs(sR - (n - 2) * dR).max(), np.abs(sA - (n - 1) * dA).max()) / sc
        cdR = host(build_field(ops, hpsi, phi, ('c', (0, 0)), offs)[0]) / U
        worst['sum cdb'] = np.abs(sum(img('cdb', d)[0] for d, _, _ in offs) - (cdR - dR)).max() / sc
        print(f'{L1}x{L2} tw {np.round(tw, 3)} ({nu},{nd}) N={cl.N}, k {ik}: field identities, max error / |d|: '
              + ', '.join(f'{k} {v:.1e}' for k, v in worst.items()))
        del hpsi, psi

        class Ar:
            m, mres, tol, w0s, w0p, share, emax, maxpoles, nacc, nb, krylov, c64 = 300, 300, 1e-10, [0.1, 0.3], 0.3, 0.15, \
                5.0, 3, 2, 3, 5, False
            ks = [0, ik]
            save_each = None
        r = run(cl, U, nu, nd, Ar, log=lambda s: None)
        Bs = bases(r['labs'])
        for k in r['kidx']:
            msg = []
            for iw, w0 in enumerate(Ar.w0s):
                lc, P, W = lam_c(r, k, w0)
                Gc = (W / (1j * w0 - P)).sum()
                m = closure(r[f'S_{k}'], r[f'M1_{k}'], r[f'G_{k}'][iw], 1j * w0 + r['mu'], r['mu'], w0, [0], 1e-8)
                msg.append(f'w0 {w0:g}: |G_cc - G_c| {abs(r[f"G_{k}"][iw][0, 0] - Gc) / abs(Gc):.1e}, '
                           f'lam(c)/lam_c {m["prop"] / lc:.6f}')
                mm = {b: closure(r[f'S_{k}'], r[f'M1_{k}'], r[f'G_{k}'][iw], 1j * w0 + r['mu'], r['mu'], w0, Bs[b], 1e-8)
                      for b in Bs if b != 'c'}
                msg.append('  ' + ' '.join(f'{b} {v["prop"] / lc:.3f}(rk {v["rank"]})' for b, v in mm.items()))
            npol = len(r[f'pole_s_{k}'])
            l2 = content(r[f'S_{k}'], r[f'B_{k}'], Bs['W'])[npol] if npol else np.nan
            print(f'    k {k}: ' + '; '.join(msg[:1]) + f'; l2 content {l2:.6f}; {npol} poles, content W2+KW+l '
                  + ' '.join(f'{c:.3f}' for c in content(r[f'S_{k}'], r[f'B_{k}'], Bs['W2+KW+l'])[:npol]))
            for s in msg[1:]:
                print('      ' + s)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['test', 'run', 'analyze'])
    p.add_argument('files', nargs='*')
    p.add_argument('--L1', type=int, nargs=2, default=[4, 0])
    p.add_argument('--L2', type=int, nargs=2, default=[0, 4])
    p.add_argument('--twist', type=float, nargs=2, default=[1 / 3, 1 / 3], help='boundary twist in units of pi')
    p.add_argument('--tp', type=float, default=-0.3)
    p.add_argument('--U', type=float, default=8.0)
    p.add_argument('--nsig', type=int, default=7)
    p.add_argument('--ndn', type=int, default=None)
    p.add_argument('--ks', type=int, nargs='+', default=None)
    p.add_argument('--m', type=int, default=400, help='Lanczos steps per sector (electron chain)')
    p.add_argument('--mres', type=int, default=600, help='max Lanczos steps per resolvent column')
    p.add_argument('--tol', type=float, default=1e-9, help='resolvent convergence (relative change over 10 steps)')
    p.add_argument('--w0s', type=float, nargs='+', default=[0.1, 0.2, 0.3])
    p.add_argument('--w0p', type=float, default=0.3, help='w0 of the pole selection (as pole_fields)')
    p.add_argument('--share', type=float, default=0.15)
    p.add_argument('--emax', type=float, default=1.5)
    p.add_argument('--maxpoles', type=int, default=3)
    p.add_argument('--nacc', type=int, default=3)
    p.add_argument('--nb', type=int, default=4, help='resolvent columns per host product (host memory)')
    p.add_argument('--c64', action='store_true', help='keep resolvent columns as complex64 on the host (memory)')
    p.add_argument('--krylov', type=int, default=10)
    p.add_argument('--cut', type=float, default=1e-8, help='analyze: relative S eigenvalue cut')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    if a.mode == 'test':
        test(a)
        sys.exit()
    if a.mode == 'analyze':
        analyze(a.files, a.out, a.cut)
        sys.exit()
    cl = Cluster(a.L1, a.L2, twist=np.pi * np.array(a.twist), tp=a.tp)
    nd = a.nsig if a.ndn is None else a.ndn
    print(f'{cl.name()} N={cl.N} ({a.nsig},{nd}) U={a.U} tp={a.tp}', flush=True)
    outdir = a.out or 'results/closure_fields'
    os.makedirs(outdir, exist_ok=True)
    nt = f'n{a.nsig}' if nd == a.nsig else f'n{a.nsig}_{nd}'
    tag = '' if a.ks is None else '_k' + '-'.join(str(k) for k in a.ks)
    fn = os.path.join(outdir, f'{cl.name()}_U{a.U:g}_{nt}{tag}.npz')
    a.save_each = lambda r: np.savez_compressed(fn, **r)
    r = run(cl, a.U, a.nsig, nd, a, log=lambda s: print(s, flush=True))
    np.savez_compressed(fn, **r)
    print(f'  saved {fn}', flush=True)
