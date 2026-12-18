"""Channel decomposition of the hidden-fermion self-energy Sigma_qt (GPU).

Mori chain of c_{k,up} as a Lanczos run in V = H_{N-1} (+) H_{N+1} with K = (E0 - H) (+) (H - E0) and the start vector
l_0 = (c_k|psi>, c_k^dag|psi>)/sqrt(n0): l_1 is the hidden fermion qt_k, l_2 = chi_k, and the tail of the chain (n >= 2)
is the self-energy Sigma_qt = b_1^2 G^(2). With H_kin = sum_im h_im c^dag_i c_m and d_i = c_{i,up} n_{i,dn}, the hopping
part of [d_k, H] splits exactly into three bond composites (phi_i = e^{-ik.r_i}/sqrt(N), or cos(k.r_i)/sqrt(N) in real mode):
  X_N =  sum_i phi_i sum_m h_im c_{m,up} n_i / 2                          charge
  X_S = -sum_i phi_i sum_m h_im (c_{m,up} S^z_i + S^-_i c_{m,dn})         spin (the SU(2) singlet (S_i . sigma c_m)_up)
  X_P =  sum_i phi_i sum_m h_mi c^dag_{m,dn} c_{i,up} c_{i,dn}            pair (the partner leaves a doublon)
Everything else in [c_k, H] and [d_k, H] lies in span{c_k, d_k}, so with Q projecting off l_0, l_1:
  Q (X_N + X_S + X_P) = kappa l_2,   kappa = b_1 b_0 sqrt(n0) / U.
A run stores <u_a|l_n> for u_a = (X_a|psi>, X_a^dag|psi>) at every Lanczos step (one pass per channel in complex mode, where
the imaginary part needs i u_a). A Ritz vector y_j of the tail has the channel amplitudes A_aj = sum_{n>=2} y_j(n) <u_a|l_n>
with sum_a A_aj = kappa y_j(0) (the pair channel can be taken as this remainder).
Real mode (twist 0 or 1 per direction) uses cos seeds, valid only if the ground state has a definite momentum up to k -> -k
(odd-N S = 1/2 ground states on the 4x4 are +-K degenerate: use a complex twist there). A ground state degenerate across
momentum classes (ed2d.ground_components) is split: one set of chains per class, keys suffixed _g<j>, weights comp_w
(equal weight per momentum); analyze_chi_channels.py pools the classes as separate samples.

GPU access is blocked inside the Claude Code sandbox; run outside it.
  python dev/chi_channels.py test
  python dev/chi_channels.py run --L1 4 0 --L2 0 4 --twist 0.3333 0.3333 --tp -0.3 --U 8 --nsig 7 [--ndn 6] [--chans S N]
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal

_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
from ed2d import Cluster, _G, ground_components, lanczos_gs, on_device  # noqa: E402


def hop_matrix(cl):
    """h_im with H_kin = sum_im h_im c^dag_i c_m (all hopping weights 1, t' inside the bond amplitudes)."""
    h = np.zeros((cl.N, cl.N), dtype=complex)
    for i, j, s in cl.bonds:
        h[i, j] -= s
        h[j, i] -= np.conj(s)
    return h


class Ops:
    def __init__(self, cl, U):
        self.G, self.cl, self.U, self.secs = _G(), cl, U, {}
        self.nd = self.G.scalar_doubles()

    def sec(self, a, b):
        if (a, b) not in self.secs:
            self.secs[(a, b)] = self.G.Sector(a, b)
        return self.secs[(a, b)]

    def vec(self, s):
        v = self.G.DVec(self.sec(*s).dim * self.nd)
        v.zero()
        return v

    def op(self, src, tgt, x, coef, add, spin):
        """y = sum_j coef_j c_{j,spin}(^dag) x as a new vector of sector tgt = (nup, ndn)."""
        y = self.G.DVec(self.sec(*tgt).dim * self.nd)
        self.G.apply_op(self.sec(*src), self.sec(*tgt), x, y, np.ascontiguousarray(coef, dtype=complex), 0, add, spin)
        return y


def build_v0(ops, psi, nu, nd, phi):
    s0 = (nu, nd)
    return [ops.op(s0, (nu - 1, nd), psi, phi, False, 0), ops.op(s0, (nu + 1, nd), psi, np.conj(phi), True, 0)]


def build_channel(ops, psi, nu, nd, phi, h, ch, fac=1.0):
    """fac (X_ch|psi>, X_ch^dag|psi>) in sectors (nu-1, nd) and (nu+1, nd); fac = 1j gives i u without a host copy."""
    G, N = ops.G, ops.cl.N
    s0, R, A = (nu, nd), (nu - 1, nd), (nu + 1, nd)
    uR, uA = ops.vec(R), ops.vec(A)
    for i in range(N):
        e = np.zeros(N)
        e[i] = 1.0
        aim = phi[i] * h[i, :]                                     # coefficient of c_m (removal side)
        bim = phi[i] * h[:, i]                                     # h_mi (pair channel)
        aimR, aimA, bimR, bimA = fac * aim, fac * np.conj(aim), fac * bim, fac * np.conj(bim)
        if ch in 'SN':
            tU = ops.op(s0, (nu - 1, nd), psi, e, False, 0)        # c_{i,up} psi
            tD = ops.op(s0, (nu, nd - 1), psi, e, False, 1)        # c_{i,dn} psi
            nU = ops.op((nu - 1, nd), s0, tU, e, True, 0)          # n_{i,up} psi
            nD = ops.op((nu, nd - 1), s0, tD, e, True, 1)          # n_{i,dn} psi
            if ch == 'N':
                G.axpy(nU, 1.0, nD)
                G.scale(nU, 0.5)                                   # n_i psi / 2
                G.axpy(uR, 1.0, ops.op(s0, R, nU, aimR, False, 0))
                G.axpy(uA, 1.0, ops.op(s0, A, nU, aimA, True, 0))
            else:
                G.axpy(nU, -1.0, nD)
                G.scale(nU, 0.5)                                   # S^z_i psi
                G.axpy(uR, -1.0, ops.op(s0, R, nU, aimR, False, 0))
                G.axpy(uA, -1.0, ops.op(s0, A, nU, aimA, True, 0))
                sm = ops.op((nu - 1, nd), (nu - 1, nd + 1), tU, e, True, 1)    # S^-_i psi = c^dag_{i,dn} c_{i,up} psi
                G.axpy(uR, -1.0, ops.op((nu - 1, nd + 1), R, sm, aimR, False, 1))
                del sm
                sp = ops.op((nu, nd - 1), (nu + 1, nd - 1), tD, e, True, 0)    # S^+_i psi = c^dag_{i,up} c_{i,dn} psi
                G.axpy(uA, -1.0, ops.op((nu + 1, nd - 1), A, sp, aimA, True, 1))
                del sp
            del tU, tD, nU, nD
        else:
            tD = ops.op(s0, (nu, nd - 1), psi, e, False, 1)
            b = ops.op((nu, nd - 1), (nu - 1, nd - 1), tD, e, False, 0)         # c_{i,up} c_{i,dn} psi
            G.axpy(uR, 1.0, ops.op((nu - 1, nd - 1), R, b, bimR, True, 1))
            tA = ops.op(s0, (nu + 1, nd), psi, e, True, 0)                     # c^dag_{i,up} psi
            bd = ops.op((nu + 1, nd), (nu + 1, nd + 1), tA, e, True, 1)        # c^dag_{i,dn} c^dag_{i,up} psi
            G.axpy(uA, 1.0, ops.op((nu + 1, nd + 1), A, bd, bimA, False, 1))
            del tD, b, tA, bd
    return [uR, uA]


def lanczos_chain(ops, nu, nd, E0, v, us, m):
    """Lanczos in V from v (overwritten); returns a, b, ||v||^2 and the overlaps <u|l_n> for us = [(u, iu or None), ...]."""
    G, U = ops.G, ops.U
    R, A = ops.sec(nu - 1, nd), ops.sec(nu + 1, nd)

    def dot2(x, y):
        return G.dot(x[0], y[0]) + G.dot(x[1], y[1])

    def axpy2(y, a, x):
        G.axpy(y[0], a, x[0])
        G.axpy(y[1], a, x[1])

    def scale2(x, a):
        G.scale(x[0], a)
        G.scale(x[1], a)

    n2 = dot2(v, v)
    scale2(v, 1 / np.sqrt(n2))
    vp = [G.DVec(v[0].n), G.DVec(v[1].n)]
    w = [G.DVec(v[0].n), G.DVec(v[1].n)]
    al, be, ov = [], [], []
    for it in range(m):
        ov.append([dot2(u, v) + (1j * dot2(iu, v) if iu is not None else 0) for u, iu in us])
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
        vp, v, w = v, w, vp
        scale2(v, 1 / b)
    del vp, v, w
    return np.array(al), np.array(be), n2, np.array(ov, dtype=complex).T


def run(cl, U, nu, nd, m=200, ks=None, chans=('S', 'N'), log=print, split=True):
    G = _G()
    G.set_model(cl.N, *cl.coeffs(1.0, 1.0, 1.0))
    ops = Ops(cl, U)
    h = hop_matrix(cl)
    if not cl.cplx:
        h = h.real
    t0 = time.time()
    E0, psi, info = lanczos_gs(ops.sec(nu, nd), U)
    Em = lanczos_gs(ops.sec(nu - 1, nd), U, want=False)[0]
    Ep = lanczos_gs(ops.sec(nu + 1, nd), U, want=False)[0]
    mu = (Ep - Em) / 2
    log(f'  ground ({nu},{nd}) E0={E0:.10f} ritz_gap={info["ritz_gap"]:.2e} mu={mu:.6f} cplx={cl.cplx} '
        f'({time.time() - t0:.1f}s)')
    out = dict(N=cl.N, sites=cl.sites, ks=cl.ks, eps=cl.eps, theta=cl.theta, tp=cl.tp, U=U, nup=nu, ndn=nd,
               n=(nu + nd) / cl.N, E0=E0, mu=mu, E0_m=Em, E0_p=Ep, ritz_gap=info['ritz_gap'], resid=info['resid'],
               h=h, chans=np.array(chans), cplx=cl.cplx)
    ks = list(range(cl.N)) if ks is None else list(ks)
    out['kidx'] = np.array(ks)
    comps, ginfo = ground_components(cl, ops.sec(nu, nd), psi, U, nu + nd, log=log, split=split)
    del psi
    out.update(ginfo)
    out['ncomp'] = len(comps)                                      # > 1: chains per degenerate momentum class, keys _g<j>
    out['comp_w'] = np.array([w for _, w, _ in comps])
    for j, (v, w, c) in enumerate(comps):
        sfx = '' if len(comps) == 1 else f'_g{j}'
        if len(comps) > 1:
            log(f'  component {j}: momenta {np.round(out["gs_P"][c] / np.pi, 4).tolist()}pi, weight {w:.4f}')
        v = on_device(v)
        out.update(chains(cl, ops, v, nu, nd, E0, U, h, ks, chans, m, sfx, log, t0))
        del v
    del comps
    return out


def chains(cl, ops, psi, nu, nd, E0, U, h, ks, chans, m, sfx, log, t0):
    """Mori chains and channel overlaps at every k in ks for the ground state psi (keys al_/be_/n2_/ov_/kappa_<ik><sfx>)."""
    out = {}
    passes = [chans] if not cl.cplx else [(c,) for c in chans]      # complex mode: one channel per pass (memory)
    for ik in ks:
        k = cl.ks[ik]
        phi = (np.cos(cl.sites @ k) if not cl.cplx else np.exp(-1j * cl.sites @ k)) / np.sqrt(cl.N)
        ov, ref = [], None
        for chs in passes:
            us = []
            for c in chs:
                us.append((build_channel(ops, psi, nu, nd, phi, h, c),
                           build_channel(ops, psi, nu, nd, phi, h, c, 1j) if cl.cplx else None))
            v0 = build_v0(ops, psi, nu, nd, phi)
            al, be, n2, o = lanczos_chain(ops, nu, nd, E0, v0, us, m)
            del us, v0
            if ref is None:
                ref = (al, be, n2)
            else:                                                  # the chain does not depend on the pass
                assert len(al) == len(ref[0]) and np.allclose(al[:20], ref[0][:20], atol=1e-8), 'chain changed between passes'
            ov.append(o)
        al, be, n2 = ref
        ov = np.vstack(ov)
        kappa = be[1] * be[0] * np.sqrt(n2) / U
        out.update({f'al_{ik}{sfx}': al, f'be_{ik}{sfx}': be, f'n2_{ik}{sfx}': n2, f'ov_{ik}{sfx}': ov,
                    f'kappa_{ik}{sfx}': kappa})
        msg = ' '.join(f'{c}={ov[j, 2].real / kappa:+.3f}' for j, c in enumerate(chans))
        log(f'  k={np.round(k / np.pi, 3)}pi steps={len(al)} b1^2={be[1] ** 2:.5f} static share of chi: {msg} '
            f'({time.time() - t0:.1f}s)')
    return out


def test():
    """Small clusters: (1) the chain (ensemble over degenerate classes) reproduces G_c of ed2d.run, (2) sum_a <u_a|l_n> =
    kappa delta_{n2} for n >= 2 per class."""
    import ed2d
    for L1, L2, tw, nu, nd, tp in (((4, 0), (0, 2), (1, 1), 3, 3, -0.3), ((4, 0), (0, 2), (0, 1), 4, 3, -0.3),
                                   ((4, 0), (0, 2), (1 / 3, 1 / 2), 3, 3, -0.3), ((4, 0), (0, 2), (1 / 3, 1 / 2), 4, 3, -0.3),
                                   ((3, 0), (0, 3), (0.25, 0.6), 4, 3, -0.3),
                                   ((3, 0), (0, 3), (0, 0), 4, 3, 0.0)):           # two degenerate +-K classes
        cl = Cluster(L1, L2, twist=np.pi * np.array(tw), tp=tp)
        r = run(cl, 8.0, nu, nd, m=300, chans=('S', 'N', 'P'), log=lambda s: None)
        ref = ed2d.run(cl, 1.0, 1.0, 1.0, 8.0, nu, kinds=('c',), m=300, ks_m=list(range(cl.N)), ks_p=list(range(cl.N)),
                       log=lambda s: None, ndn=nd, spin0=nu != nd)
        trig = 'exp' if cl.cplx else 'cos'
        errG = errc = errk = 0.0
        sfx = [''] if r['ncomp'] == 1 else [f'_g{j}' for j in range(r['ncomp'])]
        for ik in r['kidx']:
            P, W = [], []
            for side, sgn in (('m', -1), ('p', 1)):
                if f'P_{side}_{ik}_c_{trig}' in ref:
                    P.append(sgn * (ref[f'P_{side}_{ik}_c_{trig}'] - ref['E0']))
                    W.append(ref[f'W_{side}_{ik}_c_{trig}'])
            P, W = np.concatenate(P), np.concatenate(W)
            for z in (0.5j, 1.0 + 0.8j, -2.0 + 0.6j):
                g1 = 0
                for x, w in zip(sfx, r['comp_w']):                 # ensemble over degenerate momentum classes
                    ev, S = eigh_tridiagonal(r[f'al_{ik}{x}'], r[f'be_{ik}{x}'])
                    g1 += w * (S[0] ** 2 / (z - ev)).sum() * r[f'n2_{ik}{x}']
                g2 = (W / (z - P)).sum()
                errG = max(errG, abs(g1 - g2) / abs(g2))
            for x in sfx:
                s, kap = r[f'ov_{ik}{x}'].sum(axis=0), r[f'kappa_{ik}{x}']
                errk = max(errk, abs(s[2] - kap) / kap)
                errc = max(errc, np.abs(s[3:8]).max() / kap)
        print(f'{L1}x{L2} tw {np.round(tw, 3)} ({nu},{nd}) cplx {cl.cplx} gap {r["ritz_gap"]:.1e} classes {r["ncomp"]}: '
              f'G_c vs ed2d.run {errG:.1e}; sum_a <u_a|l_2> vs kappa {errk:.1e}; sum_a <u_a|l_n>, n >= 3: {errc:.1e}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['test', 'run'])
    p.add_argument('--L1', type=int, nargs=2, default=[4, 0])
    p.add_argument('--L2', type=int, nargs=2, default=[0, 4])
    p.add_argument('--twist', type=float, nargs=2, default=[1, 1], help='boundary twist in units of pi')
    p.add_argument('--tp', type=float, default=-0.3)
    p.add_argument('--U', type=float, default=8.0)
    p.add_argument('--nsig', type=int, default=7)
    p.add_argument('--ndn', type=int, default=None)
    p.add_argument('--m', type=int, default=200)
    p.add_argument('--ks', type=int, nargs='+', default=None)
    p.add_argument('--chans', nargs='+', default=['S', 'N'], choices=['S', 'N', 'P'])
    p.add_argument('--out', default='results/chi_channels')
    p.add_argument('--no-split', action='store_true', help='keep the Lanczos mixture of a degenerate ground state')
    args = p.parse_args()
    if args.mode == 'test':
        test()
        sys.exit()
    cl = Cluster(args.L1, args.L2, twist=np.pi * np.array(args.twist), tp=args.tp)
    nd = args.nsig if args.ndn is None else args.ndn
    print(f'{cl.name()} N={cl.N} ({args.nsig},{nd}) U={args.U} tp={args.tp}', flush=True)
    r = run(cl, args.U, args.nsig, nd, m=args.m, ks=args.ks, chans=tuple(args.chans), log=lambda s: print(s, flush=True),
            split=not args.no_split)
    os.makedirs(args.out, exist_ok=True)
    nt = f'n{args.nsig}' if nd == args.nsig else f'n{args.nsig}_{nd}'
    fn = os.path.join(args.out, f'{cl.name()}_U{args.U:g}_{nt}.npz')
    np.savez_compressed(fn, **r)
    print(f'  saved {fn}', flush=True)
