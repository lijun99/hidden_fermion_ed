"""Operator content of the self-energy poles in the complete two-site composite basis (GPU).

Each pole s_j of Sigma_c is an eigenvector Psi_j of Q K Q (Q projects off l_0 = c_k), the operator the electron reaches
(the q~ column of the residue; degenerate states the electron cannot reach are filtered out by the Krylov space). Here
Psi_j is built explicitly: pass 1 runs the Lanczos chain of c_k in V = H_{N-1} (+) H_{N+1} (metric = <{A, B^+}>) until
the selected low-energy poles converge, pass 2 reruns it and accumulates Psi_j = sum_n y_j(n) l_n on the GPU.

Field basis (spin-up removal, Bloch phase phi_j = e^{-ik.r_j}/sqrt(N) at the electron site, offsets d != 0 to every other
site, one representative each):
  nu_d = c_{j,up} n_{j+d,up},  nd_d = c_{j,up} n_{j+d,dn},  sf_d = c_{j,dn} S^-_{j+d},
  pr_d = c^dag_{j+d,dn} c_{j,up} c_{j,dn}   (Bloch phase at the pair site j; twist phase on the wrapped c^dag),
plus c and d = c_up n_dn (d = 0). These are all three-fermion composites on two sites: the electron dressed by one spin,
charge or pair fluctuation at any separation (c_{k-p} S_p, c_{k-p} n_p, Delta_p-type for every p). The span contains
q~ = span{c, d} - c, the (pi, pi) fields chi_Q = {z_Q, f_Q} and r_Q of ed2d.register_pfield (any momentum), and the
exact second link l_2 (spin-, charge- and pair-assisted hopping of q over the t and t' bonds): its content is printed
as a check and must be 1. "else" = 1 - content(all) lies in composites on three or more sites.

Content of Psi in a field subset U: B_U^+ S_UU^{-1} B_U (S = Gram matrix, B_a = <u_a|Psi>), on the host (fields stored
as complex64). Complex (twisted) clusters only.

GPU access is blocked inside the Claude Code sandbox; run outside it.
  python dev/pole_fields.py test
  python dev/pole_fields.py run --L1 4 0 --L2 0 4 --twist 0.3333 0.3333 --tp -0.3 --U 8 --nsig 7 [--ks 0 2 ...]
  python dev/pole_fields.py analyze results/pole_fields/*.npz [--out FILE]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
from ed2d import Cluster, _G, cluster_offsets, lanczos_gs  # noqa: E402

TYPES = ('nu', 'nd', 'sf', 'pr')


class Ops:
    def __init__(self, cl, U, nu, nd):
        self.G, self.cl, self.U, self.secs = _G(), cl, U, {}
        self.nu, self.nd = nu, nd

    def sec(self, a, b):
        if (a, b) not in self.secs:
            self.secs[(a, b)] = self.G.Sector(a, b)
        return self.secs[(a, b)]

    def vec(self, s):
        v = self.G.DVec(self.sec(*s).dim * self.G.scalar_doubles())
        v.zero()
        return v

    def op(self, src, tgt, x, coef, add, spin, kind=0, nb=None, same=False):
        """sum_j coef_j o_{j,spin}(^dag) x, o_j = c_j f_kind(n_{nb[j], s}) (ed2d_gpu.apply_op), as a new vector of sector tgt."""
        y = self.vec(tgt)
        self.G.apply_op(self.sec(*src), self.sec(*tgt), x, y, np.ascontiguousarray(coef, dtype=complex), kind, add, spin,
                        nb, same)
        return y


def host(v):
    """DVec (complex, interleaved) -> complex128 numpy array."""
    return v.to_numpy().view(np.complex128)


def offsets(cl):
    """Offsets d (one representative per other site) with, for every j, the site j + d and its winding n."""
    out = []
    for d in cluster_offsets(cl):
        m, wind = zip(*[cl.reduce(r + np.array(d)) for r in cl.sites])
        out.append((d, np.array(m, dtype=np.int32), np.array(wind)))
    return out


def field_list(cl):
    lab = [('c', (0, 0)), ('d', (0, 0))]
    for d, _, _ in offsets(cl):
        lab += [(t, d) for t in TYPES]
    return lab


def build_field(ops, psi, phi, lab, offs):
    """(O psi, O^dag psi) for field lab = (type, d) at Bloch phases phi (electron site; pair site for pr)."""
    nu, nd = ops.nu, ops.nd
    s0, R, A = (nu, nd), (nu - 1, nd), (nu + 1, nd)
    t, d = lab
    cphi = np.conj(phi)
    if t == 'c':
        return ops.op(s0, R, psi, phi, False, 0), ops.op(s0, A, psi, cphi, True, 0)
    if t == 'd':
        return ops.op(s0, R, psi, phi, False, 0, 3), ops.op(s0, A, psi, cphi, True, 0, 3)
    _, m, wind = next(o for o in offs if o[0] == d)
    if t in ('nu', 'nd', 'sf'):
        kind, same = (4, False) if t == 'sf' else (3, t == 'nu')
        return (ops.op(s0, R, psi, phi, False, 0, kind, m, same), ops.op(s0, A, psi, cphi, True, 0, kind, m, same))
    # pr_d = sum_j phi_j c^dag_{R_j, dn} c_{j,up} c_{j,dn}, R_j = r_j + d = r_m + A n: c^dag_R = e^{-i theta.n} c^dag_m
    G, N = ops.G, ops.cl.N
    tw = np.exp(1j * wind @ ops.cl.theta)
    uR, uA = ops.vec(R), ops.vec(A)
    for j in range(N):
        e = np.zeros(N)
        e[j] = 1.0
        f = np.zeros(N, dtype=complex)
        f[m[j]] = phi[j] / tw[j]
        t1 = ops.op(s0, (nu, nd - 1), psi, e, False, 1)                 # c_{j,dn} psi
        t2 = ops.op((nu, nd - 1), (nu - 1, nd - 1), t1, e, False, 0)     # c_{j,up} c_{j,dn} psi
        del t1
        G.axpy(uR, 1.0, ops.op((nu - 1, nd - 1), R, t2, f, True, 1))
        del t2
        # O^dag psi = conj(phi_j) e^{i theta.n} c^dag_{j,dn} c^dag_{j,up} c_{m,dn} psi
        t1 = ops.op(s0, (nu, nd - 1), psi, np.conj(f), False, 1)
        t2 = ops.op((nu, nd - 1), (nu + 1, nd - 1), t1, e, True, 0)
        del t1
        G.axpy(uA, 1.0, ops.op((nu + 1, nd - 1), A, t2, e, True, 1))
        del t2
    return uR, uA


def build_v0(ops, psi, phi):
    nu, nd = ops.nu, ops.nd
    return [ops.op((nu, nd), (nu - 1, nd), psi, phi, False, 0), ops.op((nu, nd), (nu + 1, nd), psi, np.conj(phi), True, 0)]


def side_chain(ops, sec, x, E0, sgn, m, acc_c=()):
    """Lanczos of K_side = sgn (H - E0) in sector sec from x (DVec, overwritten). acc_c: coefficient arrays c (c[n]
    multiplies v_n). Returns al, be, |x|^2 and the accumulated vectors (host)."""
    G, U = ops.G, ops.U
    S = ops.sec(*sec)
    n2 = G.dot(x, x)
    v = x
    G.scale(v, 1 / np.sqrt(n2))
    acc = [ops.vec(sec) for _ in acc_c]
    vp, w = G.DVec(v.n), G.DVec(v.n)
    al, be = [], []
    for it in range(m):
        for a, c in zip(acc, acc_c):
            if it < len(c):
                G.axpy(a, float(c[it]), v)
        G.hmul(S, v, w, U, -E0)
        if sgn < 0:
            G.scale(w, -1.0)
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
    del vp, v, w
    out = [host(a) for a in acc]
    del acc
    return np.array(al), np.array(be), n2, out


def tri(al, be):
    n = len(al)
    return np.diag(al) + np.diag(be[:n - 1], 1) + np.diag(be[:n - 1], -1)


def gpoles(ch, mu, n=None):
    """Poles (omega = K eigenvalue - mu) and weights of G_c from the two side chains, optionally truncated to n steps."""
    P, W = [], []
    for al, be, n2 in ch:
        k = len(al) if n is None else min(n, len(al))
        ev, Y = np.linalg.eigh(tri(al[:k], be[:k]))
        P.append(ev - mu)
        W.append(n2 * Y[0] ** 2)
    return np.concatenate(P), np.concatenate(W)


def phi_poles(P, W):
    """Poles of Sigma_q~ = b_1^2 G^(2) from the G_c measure (energies from mu, normalized measure): positions, residues g^2
    (as dev/pgpole/hubbard_levels.sigq_poles) and a_0 (= first moment of G_c)."""
    from analyze_cf import lanczos_measure
    a, b = lanczos_measure(np.asarray(P, float), np.asarray(W, float))
    n = min(len(a) - 2, len(b) - 1)
    T = np.diag(a[2:n + 2]) + np.diag(b[2:n + 1], 1) + np.diag(b[2:n + 1], -1)
    e, v = np.linalg.eigh(T)
    return e, b[1] ** 2 * v[0] ** 2, a[0]


def select(P, W, w0, share, emax, maxpoles):
    """Low-energy poles of Sigma_c (sigma_poles of the G_c measure, as in pole_content.py): top one by c = R/(s^2 + w0^2)
    within |s| <= emax, plus those with share >= share."""
    from analyze_sigpole import sigma_poles
    s, R = sigma_poles(P, W)
    c = R / (s ** 2 + w0 ** 2)
    lam = c.sum()
    order = [j for j in np.argsort(-c) if abs(s[j]) <= emax]
    keep = [j for i, j in enumerate(order) if i == 0 or c[j] >= share * lam][:maxpoles]
    return [dict(s=s[j], R=R[j], share=c[j] / lam, lam=lam, V2=R.sum()) for j in keep]


def chain(ops, psi, phi, E0, m, acc_y=(), check=None):
    """Lanczos in V from l_0 = (c_k psi, c_k^dag psi)/norm. acc_y: coefficient arrays y (y[n-1] multiplies l_n, n >= 1);
    returns al, be, n2 and the accumulated vectors (host). check(al, be) -> True stops (pass 1)."""
    G, U = ops.G, ops.U
    nu, nd = ops.nu, ops.nd
    R, A = ops.sec(nu - 1, nd), ops.sec(nu + 1, nd)

    def dot2(x, y):
        return G.dot(x[0], y[0]) + G.dot(x[1], y[1])

    def axpy2(y, a, x):
        G.axpy(y[0], a, x[0])
        G.axpy(y[1], a, x[1])

    def scale2(x, a):
        G.scale(x[0], a)
        G.scale(x[1], a)

    v = build_v0(ops, psi, phi)
    n2 = dot2(v, v)
    scale2(v, 1 / np.sqrt(n2))
    acc = [[ops.vec((nu - 1, nd)), ops.vec((nu + 1, nd))] for _ in acc_y]
    vp = [G.DVec(v[0].n), G.DVec(v[1].n)]
    w = [G.DVec(v[0].n), G.DVec(v[1].n)]
    al, be = [], []
    for it in range(m):
        if it >= 1:
            for a, y in zip(acc, acc_y):
                if it - 1 < len(y):
                    axpy2(a, float(y[it - 1]), v)
        G.hmul(R, v[0], w[0], U, -E0)
        G.scale(w[0], -1.0)
        G.hmul(A, v[1], w[1], U, -E0)
        if it:
            axpy2(w, -be[-1], vp)
        a = dot2(w, v)
        axpy2(w, -a, v)
        al.append(a)
        b = np.sqrt(max(dot2(w, w), 0.0))
        if b < 1e-10 or it == m - 1:
            break
        be.append(b)
        if check is not None and check(al, be):
            break
        vp, v, w = v, w, vp
        scale2(v, 1 / b)
    del vp, v, w
    out = [np.concatenate([host(a[0]), host(a[1])]) for a in acc]
    del acc
    return np.array(al), np.array(be), n2, out


def kpsi(ops, x, E0):
    """K x on the host vector x = (x_R, x_A): (E0 - H) x_R (+) (H - E0) x_A."""
    G, nu, nd = ops.G, ops.nu, ops.nd
    nR = ops.sec(nu - 1, nd).dim
    out = []
    for part, s, sgn in ((x[:nR], (nu - 1, nd), -1.0), (x[nR:], (nu + 1, nd), 1.0)):
        a, b = ops.vec(s), ops.vec(s)
        a.from_numpy(np.ascontiguousarray(part).view(np.float64))
        G.hmul(ops.sec(*s), a, b, ops.U, -E0)
        out.append(sgn * host(b))
        del a, b
    return np.concatenate(out)


def kw_sources(labs):
    """Indices of the two-site composites whose commutator with H is added (c and d are left out: K c, K d lie in K_3)."""
    return [i for i, (t, _) in enumerate(labs) if t in TYPES]


def op_metric(X, P, nR, ch=1 << 22):
    """Gram matrix and overlaps in the operator metric (A|B) = <{A^+, B}> = <A psi|B psi> + conj(<A^+ psi|B^+ psi>), for
    images x = (O psi, O^+ psi) split at nR. The image map is only real-linear (cO -> (c O psi, c* O^+ psi)), so the plain
    inner product of V is not the operator metric for complex coefficients."""
    S = np.zeros((len(X), len(X)), dtype=complex)
    B = np.zeros((len(X), len(P)), dtype=complex)
    for lo, hi, cj in ((0, nR, False), (nR, X.shape[1], True)):
        for s in range(lo, hi, ch):
            e = min(s + ch, hi)
            Xc = X[:, s:e].astype(np.complex128)
            dS, dB = Xc.conj() @ Xc.T, Xc.conj() @ P[:, s:e].T
            S += dS.conj() if cj else dS
            B += dB.conj() if cj else dB
    return S, B


def run_k(ops, psi, E0, mu, phi, labs, offs, a, log):
    """Poles of Sigma_c are the zeros s_j of G_c; the pole operator is Psi_j = Q (s_j - K)^{-1} l_0 (Q projects off
    l_0 = c_k). The resolvent acts on each sector separately, where the states near s_j are at the spectral edge
    (fast Lanczos convergence, as for the spectra of ed2d.py): Psi from c = |x| (s - T)^{-1} e_1 in a second pass."""
    t0 = time.time()
    nu, nd = ops.nu, ops.nd
    sides = (((nu - 1, nd), -1), ((nu + 1, nd), 1))
    ch = []
    for (sec, sgn), x in zip(sides, build_v0(ops, psi, phi)):
        al, be, n2, _ = side_chain(ops, sec, x, E0, sgn, a.m)
        ch.append((al, be, n2))
    P, W = gpoles(ch, mu)
    keep = select(P, W, a.w0, a.share, a.emax, a.maxpoles)
    Pc, Wc = gpoles(ch, mu, n=max(len(c[0]) for c in ch) - 50)    # convergence: same poles 50 steps earlier
    from analyze_sigpole import sigma_poles
    sc, Rc = sigma_poles(Pc, Wc)
    for p in keep:
        j = int(np.argmin(np.abs(sc - p['s'])))
        p['ds50'], p['dR50'] = abs(sc[j] - p['s']), abs(Rc[j] - p['R'])
    if getattr(a, 'phi', False):                                   # poles of Sigma_q~ (phi), notes/phi_projection_plan.md
        e, g2, a0 = phi_poles(P, W)
        ec, g2c, _ = phi_poles(Pc, Wc)
        for side in (1, -1):                                       # strongest above mu, strongest below mu
            m = (side * e > 0) & (np.abs(e) <= a.emax)
            if not m.any():
                continue
            j = np.where(m)[0][np.argmax(g2[m])]
            jc = int(np.argmin(np.abs(ec - e[j])))
            keep.append(dict(s=e[j], R=g2[j], share=np.nan, lam=np.nan, V2=np.nan, ds50=abs(ec[jc] - e[j]),
                             dR50=abs(g2c[jc] - g2[j]), kind='phi', a0=a0))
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

    def opdot(x, y):                                               # operator metric (x|y)
        return np.vdot(x[:nR], y[:nR]) + np.conj(np.vdot(x[nR:], y[nR:]))
    l00 = opdot(l0, l0).real
    anyphi = any(p.get('kind') == 'phi' for p in keep)
    if anyphi:                                                     # l_1 = q~, l_2 and b_1 for the phi projections and checks
        _, be3, _, (l1, l2v) = chain(ops, psi, phi, E0, 3, acc_y=[np.array([1.0]), np.array([0.0, 1.0])])
        l11 = opdot(l1, l1).real

    def proj_off(v, u, uu):                                        # v - u (u|v)/(u|u), image-consistent (conj on the A part)
        h = opdot(u, v) / uu
        return np.concatenate([v[:nR] - h * u[:nR], v[nR:] - np.conj(h) * u[nR:]]), h
    vecs = []
    for p, ph in zip(keep, phis):
        isphi = p.get('kind') == 'phi'
        v = np.concatenate(ph)
        nv = np.sqrt(opdot(v, v).real)
        v, g = proj_off(v, l0, l00)
        p['g'] = float(abs(g) / nv)                                  # Sigma_c pole: G_c(s_j) ~ 0 at a zero of G_c
        if isphi:                                                  # phi: (l_0|v) = G_cc(eps) = 1/(eps - a_0) exactly
            p['g'] = float(abs(g * np.sqrt(l00) - 1 / (p['s'] - p['a0'])) * abs(p['s'] - p['a0']))
            v, h = proj_off(v, l1, l11)
            p['ovl1'] = float(abs(h) * np.sqrt(l11) / nv)            # (l_1|phi) ~ 0 at a pole of Sigma_q~
        p['norm'] = float(np.sqrt(opdot(v, v).real))
        v /= p['norm']
        kv = kpsi(ops, v, E0)
        kv = proj_off(kv, l0, l00)[0]
        if isphi:
            kv = proj_off(kv, l1, l11)[0]
            p['g2chk'] = float(be3[1] ** 2 * abs(opdot(l2v, v)) ** 2 / opdot(l2v, l2v).real)
        p['rayleigh'] = float(opdot(v, kv).real) - mu
        p['resid'] = float(np.sqrt(opdot(kv - (p['s'] + mu) * v, kv - (p['s'] + mu) * v).real))
        vecs.append(v)
    e2 = np.array([0.0, 1.0])                                      # exact second link l_2 (check: content 1)
    vecs += chain(ops, psi, phi, E0, 3, acc_y=[e2])[3]
    t1 = time.time()
    D = len(l0)
    kwi = kw_sources(labs) if getattr(a, 'kw', False) else []      # K = [H, .] of the two-site composites (labels kw:i:0)
    ns = list(range(3, getattr(a, 'krylov', 0) + 1))               # chain vectors l_3 .. l_L (labels kr:n:0)
    X = np.empty((len(labs) + len(kwi) + len(ns), D), dtype=np.complex64)
    row = {i: len(labs) + j for j, i in enumerate(kwi)}
    for i, lab in enumerate(labs):
        uR, uA = build_field(ops, psi, phi, lab, offs)
        x = np.concatenate([host(uR), host(uA)])
        del uR, uA
        X[i] = x
        if i in row:
            X[row[i]] = kpsi(ops, x, E0)
        del x
    for i in range(0, len(ns), a.nacc if ns else 1):
        ys = [np.eye(n)[n - 1] for n in ns[i:i + a.nacc]]           # y[n-1] multiplies l_n
        for j, v in enumerate(chain(ops, psi, phi, E0, ns[i:i + a.nacc][-1] + 1, acc_y=ys)[3]):
            X[len(labs) + len(kwi) + i + j] = v
    t2 = time.time()
    S, B = op_metric(X, np.array(vecs), nR)
    del X
    log(f'    chains {len(ch[0][0])}+{len(ch[1][0])} steps, {len(keep)} poles, fields {t2 - t1:.0f}s, gram '
        f'{time.time() - t2:.0f}s, total {time.time() - t0:.0f}s; s ' + ' '.join(f'{p["s"]:+.3f}' for p in keep)
        + '; resid ' + ' '.join(f'{p["resid"]:.1e}' for p in keep) + '; ds50 ' + ' '.join(f'{p["ds50"]:.0e}' for p in keep))
    return dict(chains=ch, S=S, B=B, poles=keep, vecs=vecs[:len(keep)] if getattr(a, 'keepvecs', False) else None)


def run(cl, U, nu, nd, a, log=print):
    G = _G()
    assert cl.cplx, 'complex (twisted) clusters only'
    G.set_model(cl.N, *cl.coeffs(1.0, 1.0, 1.0))
    ops = Ops(cl, U, nu, nd)
    t0 = time.time()
    E0, psi, info = lanczos_gs(ops.sec(nu, nd), U)
    Em = lanczos_gs(ops.sec(nu - 1, nd), U, want=False)[0]
    Ep = lanczos_gs(ops.sec(nu + 1, nd), U, want=False)[0]
    mu = (Ep - Em) / 2
    log(f'  ground ({nu},{nd}) E0={E0:.10f} ritz_gap={info["ritz_gap"]:.2e} mu={mu:.6f} ({time.time() - t0:.1f}s)')
    offs = offsets(cl)
    labs = field_list(cl)
    out = dict(N=cl.N, sites=cl.sites, ks=cl.ks, eps=cl.eps, theta=cl.theta, tp=cl.tp, U=U, nup=nu, ndn=nd, E0=E0, mu=mu,
               ritz_gap=info['ritz_gap'], labs=np.array([f'{t}:{d[0]}:{d[1]}' for t, d in labs]
                                                         + ([f'kw:{i}:0' for i in kw_sources(labs)] if getattr(a, 'kw', False) else [])
                                                         + [f'kr:{n}:0' for n in range(3, getattr(a, 'krylov', 0) + 1)]))
    ks = list(range(cl.N)) if a.ks is None else list(a.ks)
    out['kidx'] = np.array(ks)
    for ik in ks:
        phi = np.exp(-1j * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
        log(f'  k={np.round(cl.ks[ik] / np.pi, 3)}pi')
        r = run_k(ops, psi, E0, mu, phi, labs, offs, a, log)
        for side, (al, be, n2) in zip('mp', r['chains']):
            out[f'al_{side}_{ik}'], out[f'be_{side}_{ik}'], out[f'n2_{side}_{ik}'] = al, be, n2
        out[f'S_{ik}'], out[f'B_{ik}'] = r['S'], r['B']
        for key in ('s', 'R', 'share', 'lam', 'V2', 'ds50', 'dR50', 'g', 'norm', 'rayleigh', 'resid'):
            out[f'pole_{key}_{ik}'] = np.array([p[key] for p in r['poles']])
        save_phi_keys(out, ik, r['poles'])
    del psi
    return out


def save_phi_keys(out, ik, poles):
    """Pole kind ('sigc' / 'phi') and the phi checks (NaN for Sigma_c poles)."""
    out[f'pole_kind_{ik}'] = np.array([p.get('kind', 'sigc') for p in poles])
    for key in ('ovl1', 'g2chk'):
        out[f'pole_{key}_{ik}'] = np.array([p.get(key, np.nan) for p in poles])


# ---------------------------------------------------------------- analysis

def wstar(d, p):
    p = np.pi * np.asarray(p, dtype=float)
    star = {(sx * x, sy * y) for x, y in ((p[0], p[1]), (p[1], p[0])) for sx in (1, -1) for sy in (1, -1)}
    return float(np.mean([np.cos(np.dot(q, d)) for q in star]))


def subsets(labs):
    """Named field subspaces as coefficient matrices over the field basis (columns = vectors)."""
    lab = [(s.split(':')[0], (int(s.split(':')[1]), int(s.split(':')[2]))) for s in labs]
    n = len(lab)
    idx = {l: i for i, l in enumerate(lab)}
    ds = sorted({d for t, d in lab if t in TYPES})

    def cols(vs):
        return np.array(vs).T

    def unit(*keys, w=None):
        u = np.zeros(n)
        for k, c in zip(keys, w or [1] * len(keys)):
            u[idx[k]] += c
        return u

    ed = [unit(('c', (0, 0))), unit(('d', (0, 0)))]

    def pfield(p):
        z = sum(wstar(d, p) * (unit(('nu', d)) - unit(('nd', d))) / 2 for d in ds)
        f = sum(wstar(d, p) * unit(('sf', d)) for d in ds)
        r = sum(wstar(d, p) * (unit(('nu', d)) + unit(('nd', d))) / 2 for d in ds)
        return z, f, r

    zQ, fQ, rQ = pfield((1, 1))
    near = [v for p in ((1, 1), (1, 0.5), (0.5, 0.5), (1, 0)) for v in pfield(p)[:2]]
    spin = [unit(('nu', d)) - unit(('nd', d)) for d in ds] + [unit(('sf', d)) for d in ds]
    charge = [unit(('nu', d)) + unit(('nd', d)) for d in ds]
    pair = [unit(('pr', d)) for d in ds]
    return {'ed': cols(ed), 'chiQ': cols(ed + [zQ, fQ]), 'chiQ+rQ': cols(ed + [zQ, fQ, rQ]), 'spin': cols(ed + spin),
            'spin+charge': cols(ed + spin + charge), 'all': cols(ed + spin + charge + pair),
            'charge': cols(ed + charge), 'pair': cols(ed + pair), 'nearQ': cols(ed + near)}


def content(S, B, C, cut=1e-10):
    Ss = C.T @ S @ C
    Bs = C.T @ B
    w, V = np.linalg.eigh((Ss + Ss.conj().T) / 2)
    keep = w > cut * w.max()
    Z = V[:, keep].conj().T @ Bs
    return (np.abs(Z) ** 2 / w[keep, None]).sum(axis=0).real, w.max() / w[keep].min()


def analyze(files, out=None):
    hdr = (f'{"run":34s} {"x":>5s} {"k/pi":>13s} | {"s":>6s} {"R":>5s} {"share":>5s} {"lam":>5s} | {"q~":>5s} {"+chiQ":>5s} '
           f'{"+spin":>5s} {"+chrg":>5s} {"+pair":>5s} {"else":>5s} | {"nearQ":>5s} {"chrg":>5s} {"pair":>5s} | {"l2":>6s} '
           f'{"resid":>7s} {"cond":>7s}')
    lines = [__doc__.strip().splitlines()[0], 'cumulative content: q~ (span{e,d}), +chi_Q, +spin (all d), +charge, +pair '
             '(all two-site composites); nearQ: e,d + spin composites at Q, (1,1/2), (1/2,1/2), (1,0) pi (s-wave stars); '
             'charge, pair: e,d + that channel alone; l2: content of the exact second link (= 1)',
             '', hdr]
    for fn in sorted(files):
        r = dict(np.load(fn))
        sub = subsets(r['labs'])
        tag = os.path.basename(fn)[:34]
        x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
        for ik in r['kidx']:
            S, B = r[f'S_{ik}'], r[f'B_{ik}']
            k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            cs = {name: content(S, B, C) for name, C in sub.items()}
            npol = len(r[f'pole_s_{ik}'])
            l2 = cs['all'][0][npol]
            cond = cs['all'][1]
            for j in range(npol):
                c = {name: v[0][j] for name, v in cs.items()}
                lines.append(
                    f'{tag:34s} {x:5.3f} ({k[0]:+.2f},{k[1]:+.2f}) | {r[f"pole_s_{ik}"][j]:+6.2f} {r[f"pole_R_{ik}"][j]:5.2f} '
                    f'{r[f"pole_share_{ik}"][j]:5.2f} {r[f"pole_lam_{ik}"][j]:5.2f} | {c["ed"]:5.2f} {c["chiQ"]:5.2f} '
                    f'{c["spin"]:5.2f} {c["spin+charge"]:5.2f} {c["all"]:5.2f} {1 - c["all"]:5.2f} | {c["nearQ"]:5.2f} {c["charge"]:5.2f} '
                    f'{c["pair"]:5.2f} | {l2:6.4f} {r[f"pole_resid_{ik}"][j]:7.1e} {cond:7.1e}')
    txt = '\n'.join(lines)
    print(txt)
    if out:
        with open(out, 'w') as fh:
            fh.write(txt + '\n')


# ---------------------------------------------------------------- tests

def test():
    """Small twisted clusters: (1) fields at different k are orthogonal (Bloch phases, pair twist phase), (2) the exact
    second link l_2 lies in the span (content 1), (3) Psi residual, q~ content = R/V^2, (4) chi_Q content agrees with
    dev/pole_content.py on an ed2d.run of the same cluster."""
    import ed2d
    sys.path.insert(0, HERE)
    import pole_content as pc
    from analyze_sigpole import sigma_poles
    from analyze_compress_nb import poles as gpoles

    class A:
        m, w0, share, emax, maxpoles, nacc, ks = 300, 0.3, 0.15, 5.0, 3, 2, None
    G = _G()
    for L1, L2, tw, tp, nu, nd in (((4, 0), (0, 2), (1 / 3, 1 / 2), -0.3, 3, 3), ((4, 0), (0, 2), (0.31, 0.17), 0.0, 4, 4),
                                   ((3, 0), (0, 3), (0.25, 0.6), -0.3, 4, 4)):
        cl = Cluster(L1, L2, twist=np.pi * np.array(tw), tp=tp)
        G.set_model(cl.N, *cl.coeffs(1.0, 1.0, 1.0))
        ops = Ops(cl, 8.0, nu, nd)
        E0, psi, _ = lanczos_gs(ops.sec(nu, nd), 8.0)
        offs, labs = offsets(cl), field_list(cl)
        Xk = []
        for ik in range(cl.N):
            phi = np.exp(-1j * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
            Xk.append(np.array([np.concatenate([host(u) for u in build_field(ops, psi, phi, lab, offs)]) for lab in labs]))
        nrm = max(np.abs(X).max() for X in Xk)
        nR = ops.sec(nu - 1, nd).dim
        leak = max(np.abs(op_metric(np.concatenate([Xk[i], Xk[j]]), Xk[j][:1], nR)[0][:len(labs), len(labs):]).max()
                   for i in range(cl.N) for j in range(cl.N) if i != j)
        print(f'{L1}x{L2} tw {np.round(tw, 3)} tp {tp} ({nu},{nd}) N={cl.N}: {len(labs)} fields; '
              f'max cross-k overlap {leak:.1e} (field scale {nrm:.1e})')
        r = run(cl, 8.0, nu, nd, A, log=lambda s: None)
        an = subsets(r['labs'])
        ref = None
        if np.allclose(np.cos(np.pi * np.array([1, 1]) @ cl.A), 1):      # Q is a cluster momentum: compare with pole_content
            ed2d.register_pfield(cl, 'Q', (1, 1))
            kinds = ('c', 'e', 'd', 'SzQ', 'SfQ', 'e+SzQ', 'e+SfQ', 'd+SzQ', 'd+SfQ', 'SzQ+SfQ')
            ref = ed2d.run(cl, 1.0, 1.0, 1.0, 8.0, nu, kinds=kinds, m=400, ks_m=list(range(cl.N)),
                           ks_p=list(range(cl.N)), log=lambda s: None, ndn=nd)
            G.set_model(cl.N, *cl.coeffs(1.0, 1.0, 1.0))
        dchi = ds = 0.0
        worst = dict(l2=0.0, q=0.0, res=0.0, g=0.0, ds50=0.0)
        for ik in r['kidx']:
            S, B = r[f'S_{ik}'], r[f'B_{ik}']
            npol = len(r[f'pole_s_{ik}'])
            if npol == 0:
                continue
            call = content(S, B, an['all'])[0]
            ced = content(S, B, an['ed'])[0]
            worst['l2'] = max(worst['l2'], abs(call[npol] - 1))
            worst['q'] = max(worst['q'], np.abs(ced[:npol] - r[f'pole_R_{ik}'] / r[f'pole_V2_{ik}']).max())
            worst['res'] = max(worst['res'], r[f'pole_resid_{ik}'].max())
            worst['g'] = max(worst['g'], r[f'pole_g_{ik}'].max())
            worst['ds50'] = max(worst['ds50'], r[f'pole_ds50_{ik}'].max())
            if ref is not None:
                P, W = gpoles(ref, ik, 'c')
                sp, Rp = sigma_poles(P, W)
                s0 = r[f'pole_s_{ik}'][0]
                ds = max(ds, np.abs(sp - s0).min())
                c1, _ = pc.content(ref, ik, ('e', 'd', 'SzQ', 'SfQ'), {'SzQ': 'chi', 'SfQ': 'chi'}, sp[np.argmin(np.abs(sp - s0))])
                mine = content(S, B, an['chiQ'])[0][0] - content(S, B, an['ed'])[0][0]
                dchi = max(dchi, abs(c1['chi'] - mine))
        print(f'    |content(l_2) - 1| {worst["l2"]:.1e}; |q~ content - R/V^2| {worst["q"]:.1e}; max Psi residual '
              f'{worst["res"]:.1e}; |G_c(s)| {worst["g"]:.1e}; ds50 {worst["ds50"]:.1e}' + (f'; vs pole_content: top-pole |ds| {ds:.1e}, |chi_Q content diff| {dchi:.1e}'
                                         if ref is not None else ''))


def test_phi():
    """phi (pole operator of Sigma_q~) from the resolvent construction of run_k --phi, on small twisted clusters:
    (l_0|phi) = 1/(eps - a_0) before the projection (g), (l_1|phi) ~ 0 (ovl1), Q_2 K Q_2 residual, g^2 from (l_2|phi)
    against the residue of the measure, and the overlap with the Ritz vector of the chain tail T[2:, 2:] built explicitly."""
    class A:
        m, w0, share, emax, maxpoles, nacc, ks, phi, keepvecs = 300, 0.3, 0.15, 5.0, 3, 2, None, True, True
    G = _G()
    for L1, L2, tw, tp, nu, nd in (((4, 0), (0, 2), (1 / 3, 1 / 2), -0.3, 3, 3), ((3, 0), (0, 3), (0.25, 0.6), -0.3, 4, 4),
                                   ((4, 0), (0, 2), (0.31, 0.17), 0.0, 4, 3)):
        cl = Cluster(L1, L2, twist=np.pi * np.array(tw), tp=tp)
        G.set_model(cl.N, *cl.coeffs(1.0, 1.0, 1.0))
        ops = Ops(cl, 8.0, nu, nd)
        E0, psi, _ = lanczos_gs(ops.sec(nu, nd), 8.0)
        Em = lanczos_gs(ops.sec(nu - 1, nd), 8.0, want=False)[0]
        Ep = lanczos_gs(ops.sec(nu + 1, nd), 8.0, want=False)[0]
        mu = (Ep - Em) / 2
        offs, labs = offsets(cl), field_list(cl)
        nR = ops.sec(nu - 1, nd).dim
        print(f'{L1}x{L2} tw {np.round(tw, 3)} tp {tp} ({nu},{nd}) N={cl.N}, dims {nR}+{ops.sec(nu + 1, nd).dim}')

        def opdot(x, y):
            return np.vdot(x[:nR], y[:nR]) + np.conj(np.vdot(x[nR:], y[nR:]))
        for ik in range(cl.N):
            phi = np.exp(-1j * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
            r = run_k(ops, psi, E0, mu, phi, labs, offs, A, lambda s: None)
            al, be, _, _ = chain(ops, psi, phi, E0, 60)
            n = len(al)
            ev, Y = np.linalg.eigh(tri(al[2:], be[2:]))
            for p, v in zip(r['poles'], r['vecs']):
                if p.get('kind') != 'phi':
                    continue
                j = int(np.argmin(np.abs(ev - (p['s'] + mu))))
                y = np.concatenate([[0.0], Y[:, j]])                 # y[n-1] multiplies l_n
                ref = chain(ops, psi, phi, E0, n, acc_y=[y])[3][0]
                ov = abs(opdot(ref, v)) ** 2 / (opdot(ref, ref).real * opdot(v, v).real)
                print(f'  k={np.round(cl.ks[ik] / np.pi, 2)} eps {p["s"]:+.4f} (chain60 {ev[j] - mu:+.4f}) g2 {p["R"]:.4f} '
                      f'chk {p["g2chk"]:.4f} chain60 {be[1] ** 2 * Y[0, j] ** 2:.4f} | G_cc dev {p["g"]:.1e} (l1|phi) '
                      f'{p["ovl1"]:.1e} resid {p["resid"]:.1e} ds50 {p["ds50"]:.0e} | overlap with chain Ritz {ov:.8f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['test', 'test_phi', 'run', 'analyze'])
    p.add_argument('files', nargs='*')
    p.add_argument('--L1', type=int, nargs=2, default=[4, 0])
    p.add_argument('--L2', type=int, nargs=2, default=[0, 4])
    p.add_argument('--twist', type=float, nargs=2, default=[1 / 3, 1 / 3], help='boundary twist in units of pi')
    p.add_argument('--tp', type=float, default=-0.3)
    p.add_argument('--U', type=float, default=8.0)
    p.add_argument('--nsig', type=int, default=7)
    p.add_argument('--ndn', type=int, default=None)
    p.add_argument('--ks', type=int, nargs='+', default=None)
    p.add_argument('--m', type=int, default=400, help='Lanczos steps per sector')
    p.add_argument('--w0', type=float, default=0.3)
    p.add_argument('--share', type=float, default=0.15)
    p.add_argument('--emax', type=float, default=1.5)
    p.add_argument('--maxpoles', type=int, default=3)
    p.add_argument('--nacc', type=int, default=3, help='accumulators per pass 2 (GPU memory)')
    p.add_argument('--krylov', type=int, default=0, help='also store chain vectors l_3 .. l_L as fields kr:n:0 (L > 2)')
    p.add_argument('--kw', action='store_true', help='also store K = [H, .] of every two-site composite (fields kw:i:0)')
    p.add_argument('--phi', action='store_true', help='also build phi, the strongest Sigma_q~ pole above and below mu')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    if a.mode == 'test':
        test()
        sys.exit()
    if a.mode == 'test_phi':
        test_phi()
        sys.exit()
    if a.mode == 'analyze':
        analyze(a.files, a.out)
        sys.exit()
    cl = Cluster(a.L1, a.L2, twist=np.pi * np.array(a.twist), tp=a.tp)
    nd = a.nsig if a.ndn is None else a.ndn
    print(f'{cl.name()} N={cl.N} ({a.nsig},{nd}) U={a.U} tp={a.tp}', flush=True)
    r = run(cl, a.U, a.nsig, nd, a, log=lambda s: print(s, flush=True))
    outdir = a.out or 'results/pole_fields'
    os.makedirs(outdir, exist_ok=True)
    nt = f'n{a.nsig}' if nd == a.nsig else f'n{a.nsig}_{nd}'
    fn = os.path.join(outdir, f'{cl.name()}_U{a.U:g}_{nt}.npz')
    np.savez_compressed(fn, **r)
    print(f'  saved {fn}', flush=True)
