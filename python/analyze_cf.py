"""Krylov-level closure ladder from the electron continued fraction.

In the Hubbard model with any one-body hopping, [H, c_k] = -eps_k c_k - U d_k, so span{e, d} = span{c, Lc} and the Mori projection
onto span{c, Lc, ..., L^(n-1) c} is level n of the continued fraction of G_c (verified: the {e,d} residual Sigma_n is rank one and
equals the level-2 remainder). Level n fields reach n-1 bonds: level 2 = on-site {e, d}; level 3 adds the whole of [H, d]
(neighbour charge, neighbour spin flip, doublon-to-neighbour pair term) with the exact k-dependent weights; and so on.

For each k: the exact continued fraction of the discrete measure A_c (all stored poles, both sides, full reorthogonalization),
remainders Sigma^(n)(z) = b_n^2 G^(n)(z) (Sigma^(1) = Sigma_c), and
  lam_n = -Im Sigma^(n)(i w0)/w0,    W_n = int_{|w|<Lam} -Im Sigma^(n)(w + i eta)/pi dw.
Summary per run: median over k of lam_n/lam_1 and W_n/W_1 for n = 2..nmax.
  python python/analyze_cf.py results/ed2d_scan/*.npz results/ed2d18/*.npz [--w0 0.3] [--lam 0.5] [--nmax 6] [--out FILE]
"""
import argparse

import numpy as np

from analyze_compress_nb import merge_spin0, poles


def lanczos_measure(P, W):
    """a_n, b_n of the normalized discrete measure sum_j W_j delta(w - P_j); b_n couples levels n and n+1."""
    W = W / W.sum()
    m = W > 1e-14
    P, W = P[m], W[m]
    N = len(P)
    Q = np.zeros((N, N))
    Q[0] = np.sqrt(W)
    a, b = [], []
    for n in range(N):
        a.append(Q[n] @ (P * Q[n]))
        if n == N - 1:
            break
        r = P * Q[n] - a[-1] * Q[n] - (b[-1] * Q[n - 1] if n else 0)
        for _ in range(2):
            r -= Q[:n + 1].T @ (Q[:n + 1] @ r)
        bn = np.linalg.norm(r)
        if bn < 1e-9:
            break
        b.append(bn)
        Q[n + 1] = r / bn
    return np.array(a), np.array(b)


def remainders(a, b, z, nmax):
    """[Sigma^(1)(z), ..., Sigma^(nmax)(z)] for an array z."""
    N = len(a)
    g = 1.0 / (z - a[N - 1])
    G = {N - 1: g}
    for n in range(N - 2, 0, -1):
        g = 1.0 / (z - a[n] - b[n] ** 2 * g)
        G[n] = g
    return [b[n - 1] ** 2 * G[n] for n in range(1, min(nmax, N - 1) + 1)]


def run_file(fn, w0, lam, nmax, eta=0.02, dw=0.002):
    r = merge_spin0(fn)
    if r is None:
        return None
    w = np.arange(-lam, lam + dw / 2, dw)
    rows = []
    for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
        P, W = poles(r, ik, 'c')
        a, b = lanczos_measure(P, W)
        S0 = remainders(a, b, np.array([1j * w0]), nmax)
        Sw = remainders(a, b, w + 1j * eta, nmax)
        lamn = np.array([-s[0].imag / w0 for s in S0])
        Wn = np.array([np.trapz(-s.imag / np.pi, w) for s in Sw])
        k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
        rows.append((k, lamn, Wn))
    return r, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--w0', type=float, default=0.3)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--nmax', type=int, default=6)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    lines = [__doc__.strip().splitlines()[0], f'w0 = {a.w0:g}, window |w| < {a.lam:g}; columns: median over k of lam_n/lam_1 '
             f'(n = 2..{a.nmax}) | median W_n/W_1 | antinode lam_1, lam_2, lam_3', '']
    for fn in sorted(a.files):
        out = run_file(fn, a.w0, a.lam, a.nmax)
        if out is None:
            continue
        r, rows = out
        L = np.array([x[1] for x in rows])
        Wt = np.array([x[2] for x in rows])
        rl = np.median(L[:, 1:] / L[:, :1], axis=0)
        rw = np.median(Wt[:, 1:] / np.maximum(Wt[:, :1], 1e-12), axis=0)
        dan = [min(np.hypot(abs(k[0]) - 1, k[1]), np.hypot(k[0], abs(k[1]) - 1)) for k, _, _ in rows]
        an = L[int(np.argmin(dan))]
        nm = fn.split('/')[-1]
        geo = '4x4' if nm.startswith('L1_4_0_L2_0_4') else 'sh16' if nm.startswith('L1_4_1') else '18' if nm.startswith('L1_4_2') else '?'
        tag = (f"{geo:4s} {'tw' if bool(r['twisted']) else 'bc' + ''.join('%+d' % b for b in r['bc'])} U{float(r['U']):g} "
               f"t'{float(r.get('tp', 0.0)):g} x={1 - float(r['n']):.3f}")
        lines.append(f'{tag:34s} | ' + ' '.join(f'{v:6.2f}' for v in rl) + ' | ' + ' '.join(f'{v:6.2f}' for v in rw)
                     + f' | {an[0]:7.2f} {an[1]:6.2f} {an[2]:6.2f}')
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
