"""Spin-fluctuation (bosonic bath) vs hidden-fermion chain: which form reproduces the exact electron self-energy?

Input: ed2d runs with --fullk --spinq (electron spectra at every k, S^zz, S^+-, S^-+, N(p, w) at every periodic p).
Exact, per k (energies from mu): Sigma_c(z) - Sigma_inf = V^2/(z - eps_qt - Sigma_qt(z)), V^2 = b_0^2, eps_qt = a_1,
Sigma_qt = b_1^2 G^(2) (continued fraction of G_c).

Decoupled (one-loop) composite of the electron and a boson O, at T = 0, from the exact cluster spectra:
  Pi_O(k, w) = (1/N) sum_p [ A_c^-(k+p, w + nu) B_O(p, nu)  (removal: hole at k+p, boson O_p |0>)
                           + A_c^+(k+p, w - nu) B_Odag(-p, nu) (addition: electron at k+p, boson O_{-p}^dag |0>) ],
with O_p = sum_j e^{i p.r_j} O_j (so that sum_j e^{-ik.r_j} c_j O_j = sum_p c_{k+p} O_p). Channels:
  spin   (sigma.S) c for a spin-up electron: removal S^z + S^- (Sz + Sm), addition S^z + S^+ (Sz + Sp)
  charge c (n - <n>): N.
Models for Sigma_c - Sigma_inf, compared on the imaginary axis z = i w (log grid) at every k:
  SF      g^2 Pi                                  (spin-fluctuation theory: electron couples to the bath directly)
  chain   V^2 / (z - eps_qt - g'^2 Pi)            (electron -> q~ exactly, q~ -> bath)
  HI      V^2 / (z - eps_qt)                      (static q~ only: Hubbard-I/Roth level with the exact eps_qt(k))
each with g fitted (one global parameter per channel) and with the sum rule fixed (no parameter): weight of g^2 Pi equal
to V^2 (SF) or to b_1^2(k) (chain), per k.
Error: relative L2 over k and the imaginary grid; also the low-energy slope lam = -Im Sigma(i w0)/w0 at w0 = 0.3.
  python python/analyze_sf_vs_q.py results/ed2d_spq/*.npz [--chan spin charge both] [--bin 0.01] [--perk]
"""
import argparse

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import fftconvolve

from analyze_cf import lanczos_measure, remainders
from analyze_compress_nb import poles

WGRID = np.geomspace(0.05, 20.0, 80)
W0 = 0.3


def kindex(ks, k):
    d = np.mod(ks - k + np.pi, 2 * np.pi) - np.pi
    i = int(np.argmin(np.abs(d).sum(axis=1)))
    assert np.abs(d[i]).sum() < 1e-6, ('momentum not on the grid', k)
    return i


def boson(r, op, ip):
    E0 = float(r['E0'])
    P, W = [], []
    for t in ('cos', 'sin', 'exp'):
        key = f'BP_{op}_{ip}_{t}'
        if key in r:
            P.append(r[key] - E0)
            W.append(r[f'BW_{op}_{ip}_{t}'])
    if not P:
        return np.zeros(0), np.zeros(0)
    P, W = np.concatenate(P), np.concatenate(W)
    m = W > 1e-12
    return np.maximum(P[m], 0.0), W[m]


def binned(P, W, edges):
    h, _ = np.histogram(P, bins=edges, weights=W)
    return h


def bubble(r, chan, dw):
    """Pi(k) as binned spectra on a common grid: returns (centers, H[k, bin]) with the removal part at w < 0."""
    ks, ps, N = r['ks'], r['pgrid'], int(r['N'])
    hi = 40.0
    n = int(round(hi / dw))
    edges = dw * np.arange(-n, n + 1)                               # symmetric grid: cen[nb-1-i] = -cen[i]
    cen = (edges[:-1] + edges[1:]) / 2
    nb = len(cen)
    Ak = {}
    for ik in range(len(ks)):
        P, W = poles(r, ik, 'c')
        Ak[ik] = (binned(P[P < 0], W[P < 0], edges), binned(P[P > 0], W[P > 0], edges))
    ops = {'spin': (('Sz', 'Sm'), ('Sz', 'Sp')), 'charge': (('N',), ('N',))}[chan]
    Bp = {}
    for ip in range(len(ps)):
        for side, names in zip(('rm', 'ad'), ops):
            Pb = np.concatenate([boson(r, o, ip)[0] for o in names])
            Wb = np.concatenate([boson(r, o, ip)[1] for o in names])
            Bp[(side, ip)] = np.histogram(Pb, bins=np.arange(-dw / 2, hi, dw), weights=Wb)[0]   # bin j at nu = j dw
    H = np.zeros((len(ks), nb))
    for ik, k in enumerate(ks):
        for ip, p in enumerate(ps):
            jk = kindex(ks, k + p)
            hm, hp = Ak[jk]
            bm = Bp[('rm', ip)]
            bp = Bp[('ad', kindex(ps, -p))]
            # removal: w = e - nu (e < 0), via the mirrored grid (cen symmetric); addition: w = e + nu (e > 0)
            cm = fftconvolve(hm[::-1], bm)[:nb][::-1]
            cp = fftconvolve(hp, bp)[:nb]
            H[ik] += (cm + cp) / N
    return cen, H


def stieltjes(cen, h, z):
    m = h > 1e-14
    return (h[m][None, :] / (z[:, None] - cen[m][None, :])).sum(axis=1)


def exact_parts(r, ik, z):
    P, W = poles(r, ik, 'c')
    a, b = lanczos_measure(P, W)
    S1, S2 = remainders(a, b, z, 2)
    G = (W[None, :] / (z[:, None] - P[None, :])).sum(axis=1) / W.sum()
    return dict(a0=a[0], V2=b[0] ** 2, eq=a[1], b1sq=b[1] ** 2, sig=S1, sigq=S2, G=G)


def analyze(fn, chans, dw, perk):
    """Models of Sigma_c - Sigma_inf on Z = (i w grid, i w0). Metrics: relG = relative L2 of G_c = 1/(z - a_0 - Sigma) over
    k and the grid (bounded, so not dominated by the k where Sigma diverges); medS = median over k of the relative L2 of
    Sigma; lam = -Im Sigma(i w0)/w0, median over k of model/exact and the ratio at the hottest k. Couplings are fitted
    (positive) by minimizing relG."""
    r = dict(np.load(fn))
    ks = r['ks']
    Z = np.concatenate([1j * WGRID, [1j * W0]])
    ng = len(WGRID)
    ex = [exact_parts(r, ik, Z) for ik in range(len(ks))]
    a0 = np.array([e['a0'] for e in ex])[:, None]
    V2 = np.array([e['V2'] for e in ex])[:, None]
    eq = np.array([e['eq'] for e in ex])[:, None]
    b1 = np.array([e['b1sq'] for e in ex])[:, None]
    Sx = np.array([e['sig'] for e in ex])
    Gx = 1 / (Z[None, :] - a0 - Sx)
    chk = max(np.abs(Sx - V2 / (Z[None, :] - eq - np.array([e['sigq'] for e in ex]))).max(),
              np.abs(Gx - np.array([e['G'] for e in ex])).max())
    lam_x = -Sx[:, -1].imag / W0
    hot = int(np.argmax(lam_x))
    x = 1 - float(r['n'])
    tag = fn.split('/')[-1].replace('_tAA1_tAB1_tBB1', '')
    kh = np.mod(ks[hot] / np.pi + 1, 2) - 1
    print(f'{tag}  x={x:.3f}  ritz_gap={float(r["ritz_gap"]):.3f}  identity check {chk:.1e}; exact lam median '
          f'{np.median(lam_x):.2f}, hottest k/pi=({kh[0]:+.2f},{kh[1]:+.2f}) lam {lam_x[hot]:.2f}')
    nG = np.sum(np.abs(Gx[:, :ng]) ** 2)

    def relG(S):
        G = 1 / (Z[None, :] - a0 - S)
        return np.sqrt(np.sum(np.abs(G[:, :ng] - Gx[:, :ng]) ** 2) / nG)

    def metrics(S):
        medS = np.median(np.sqrt(np.sum(np.abs(S[:, :ng] - Sx[:, :ng]) ** 2, axis=1) / np.sum(np.abs(Sx[:, :ng]) ** 2, axis=1)))
        lam = -S[:, -1].imag / W0
        return relG(S), medS, np.median(lam / lam_x), lam[hot] / lam_x[hot]

    def show(name, par, S):
        g, m, l, h = metrics(S)
        print(f'  {name:26s} {par:>14s} {g:6.3f} {m:6.3f} {l:7.2f} {h:7.2f}')
        return S

    print(f'  {"model":26s} {"couplings":>14s} {"relG":>6s} {"medS":>6s} {"lam med":>7s} {"lam hot":>7s}')
    show('free electron (Sigma=0)', '-', np.zeros_like(Sx))
    show('HI: static q~', '-', V2 / (Z[None, :] - eq))
    Pi = {}
    for chan in ('spin', 'charge'):
        if chan in chans or 'both' in chans:
            cen, H = bubble(r, chan, dw)
            Pi[chan] = (np.array([stieltjes(cen, H[i], Z) for i in range(len(ks))]), H.sum(axis=1)[:, None])
    res = {}
    for chan in chans:
        names = ('spin', 'charge') if chan == 'both' else (chan,)
        P = [Pi[n][0] for n in names]
        sf = lambda lg: sum(np.exp(g) * p for g, p in zip(np.atleast_1d(lg), P))
        ch = lambda lg: V2 / (Z[None, :] - eq - sf(lg))
        out = {}
        for lab, fun in (('SF', sf), ('chain', ch)):
            if len(P) == 1:
                o = minimize_scalar(lambda lg: relG(fun(lg) if lab == 'chain' else fun(lg)), bounds=(-6, 10), method='bounded')
                lg = np.array([o.x])
            else:
                o = minimize(lambda lg: relG(fun(lg)), x0=np.array([3.0, 3.0]), method='Nelder-Mead',
                             options=dict(xatol=1e-3, fatol=1e-6, maxiter=400))
                lg = o.x
            S = show(f'{lab} {chan} fitted', ','.join(f'{np.exp(g):.3g}' for g in lg), fun(lg))
            out[lab] = S
        if len(P) == 1:
            w = Pi[names[0]][1]
            show(f'SF {chan} sum rule V^2', '-', (V2 / w) * P[0])
            out['chain_sr'] = show(f'chain {chan} sum rule b1^2', '-', V2 / (Z[None, :] - eq - (b1 / w) * P[0]))
        res[chan] = out
    if perk:
        print('  per k: lam exact | HI | ' + ' | '.join(f'SF, chain {c}' for c in chans))
        for ik, k in enumerate(ks):
            kk = np.mod(k / np.pi + 1, 2) - 1
            row = f'    k/pi=({kk[0]:+.2f},{kk[1]:+.2f}) eps={float(r["eps"][ik]):+5.2f} {lam_x[ik]:7.2f} | ' \
                  f'{-(V2[ik, 0] / (Z[-1] - eq[ik, 0])).imag / W0:6.2f}'
            for c in chans:
                row += ' | ' + ' '.join(f'{-res[c][m][ik, -1].imag / W0:6.2f}' for m in ('SF', 'chain'))
            print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--chan', nargs='+', default=['spin', 'charge', 'both'])
    ap.add_argument('--bin', type=float, default=0.01)
    ap.add_argument('--perk', action='store_true')
    a = ap.parse_args()
    for fn in a.files:
        analyze(fn, a.chan, a.bin, a.perk)


if __name__ == '__main__':
    main()
