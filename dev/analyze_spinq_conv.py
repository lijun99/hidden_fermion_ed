"""Decoupled (Born-like) estimate of Sigma_qt from the measured electron and boson spectra, versus the exact Sigma_qt.

chi_k contains sum_q eps_{k-q} (S_q . sigma c_{k-q}) and sum_q eps_{k-q} c_{k-q} n_q / 2 (dev/chi_channels.py). Decoupling
the composite into the electron at k - q and the boson at q (zero temperature) gives
  Sigma^conv_a(k, w) ~ sum_q eps_{k-q}^2 [ A_c^>(k-q) (x) B_a(q) + A_c^<(k-q) (x) B_a(q) ],
addition poles at w_c + nu, removal poles at w_c - nu, weights W_c w_B; B_S = S^zz + (S^+- + S^-+)/2, B_N = N(q, nu)/4.
Electron spectra: results/ed2d_tw4x4 (all k); boson spectra: results/ed2d_spinq_tw4x4 (all periodic q); same twist, doping.
Comparison on a common footing (pole counts differ): weights inside |w| < 1.5t are broadened (Gaussian, sigma 0.05t) and the
peak share is the largest weight within +-0.15t of any center over the weight in the window (1 = one sharp peak).
Also the kinematic spread D(k) = std of eps_{k-q} under the weight eps_{k-q}^2 S(q) (S(q) = static spin structure factor).
  python dev/analyze_spinq_conv.py  -> results/spinq_conv.txt
"""
import glob
import os
import sys

import numpy as np
from scipy.stats import spearmanr

_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
from analyze_cf import lanczos_measure  # noqa: E402
from analyze_compress_nb import merge_spin0  # noqa: E402

WIN, SIG, HALF = 1.5, 0.05, 0.15
GRID = np.arange(-WIN, WIN + 1e-9, 0.01)
TW = ('0.3333_0.3333', '0.3333_1.0000', '1.0000_1.0000')
DOPS = [('1/16', '_n8_7_s0', '_n8_7'), ('1/8', '_n7', '_n7'), ('3/16', '_n7_6_s0', '_n7_6'), ('1/4', '_n6', '_n6'),
        ('3/8', '_n5', '_n5')]
CF = 'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw{}_tpm0.3_tAA1_tAB1_tBB1_U8{}.npz'
SF = 'results/ed2d_spinq_tw4x4/L1_4_0_L2_0_4_tw{}_tpm0.3_tAA1_tAB1_tBB1_U8{}.npz'


def peak_share(s, w):
    sel = (np.abs(s) < WIN) & (w > 0)
    if not sel.any():
        return np.nan
    rho = (w[sel, None] * np.exp(-0.5 * ((GRID[None, :] - s[sel, None]) / SIG) ** 2)).sum(0)
    tot = rho.sum()
    n = int(round(HALF / 0.01))
    run = np.convolve(rho, np.ones(2 * n + 1), mode='same')
    return run.max() / tot


def side_poles(r, ik):
    """Electron poles from mu, split into removal and addition."""
    E0, mu = float(r['E0']), float(r['mu'])
    out = {}
    for side, sgn in (('m', -1), ('p', 1)):
        P, W = [], []
        for t in ('cos', 'sin', 'exp'):
            key = f'P_{side}_{ik}_c_{t}'
            if key in r:
                P.append(sgn * (r[key] - E0) - mu)
                W.append(r[f'W_{side}_{ik}_c_{t}'])
        P, W = (np.concatenate(P), np.concatenate(W)) if P else (np.zeros(0), np.zeros(0))
        keep = W > 1e-9
        out[side] = (P[keep], W[keep])
    return out


def bosons(z):
    """Boson poles (excitation energies) and weights per periodic q: spin S and charge N/4."""
    E0 = float(z['E0'])
    ps = z['pgrid']
    B = {}
    for ip in range(len(ps)):
        for ch, parts in (('S', (('Sz', 1.0), ('Sp', 0.5), ('Sm', 0.5))), ('N', (('N', 0.25),))):
            P, W = [], []
            for op, c in parts:
                for t in ('cos', 'sin', 'exp'):
                    key = f'BP_{op}_{ip}_{t}'
                    if key in z:
                        P.append(z[key] - E0)
                        W.append(c * z[f'BW_{op}_{ip}_{t}'])
            P, W = np.concatenate(P), np.concatenate(W)
            keep = W > 1e-9
            B[(ip, ch)] = (P[keep], W[keep])
    return ps, B


def kindex(ks, k):
    d = np.abs(np.mod(ks - k + np.pi, 2 * np.pi) - np.pi).sum(axis=1)
    j = int(np.argmin(d))
    assert d[j] < 1e-6, 'k - q not on the grid'
    return j


def level2(r, ik):
    from analyze_compress_nb import poles
    from incoherence_scan import level_poles
    a, b = lanczos_measure(*poles(r, ik, 'c'))
    return level_poles(a, b, 2)


def main():
    # incoherence_scan.py and planck_prefactor.py are scratch analyses outside the repo: list their folders in HF_SCRATCH_PATH
    for d in os.environ.get('HF_SCRATCH_PATH', '').split(os.pathsep)[::-1]:
        if d:
            sys.path.insert(0, d)
    from planck_prefactor import mu0
    lines = [__doc__.strip().splitlines()[0], '']
    for x, ctag, stag in DOPS:
        rows = []
        for tw in TW:
            cf, sf = CF.format(tw, ctag), SF.format(tw, stag)
            if not (os.path.exists(cf) and os.path.exists(sf)):
                continue
            r, z = merge_spin0(cf), np.load(sf)
            if float(r['ritz_gap']) < 0.02:
                continue
            ks, eps = r['ks'], r['eps']
            m0 = mu0(float(r['n']), -0.3)
            ps, B = bosons(z)
            Sq = np.array([B[(ip, 'S')][1].sum() for ip in range(len(ps))])
            el = {ik: side_poles(r, ik) for ik in range(len(ks))}
            for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
                conv = {}
                for ch in 'SN':
                    S_, W_ = [], []
                    for ip, q in enumerate(ps):
                        j = kindex(ks, ks[ik] - q)
                        g2 = eps[j] ** 2
                        nu, wb = B[(ip, ch)]
                        for side, sgn in (('m', -1), ('p', 1)):
                            sc, wc = el[j][side]
                            S_.append((sc[:, None] + sgn * nu[None, :]).ravel())
                            W_.append((g2 * wc[:, None] * wb[None, :]).ravel())
                    conv[ch] = (np.concatenate(S_), np.concatenate(W_))
                sq, rq = level2(r, ik)
                js = [kindex(ks, ks[ik] - q) for q in ps]
                w = eps[js] ** 2 * Sq
                ek = eps[js]
                D = np.sqrt((w * (ek - (w * ek).sum() / w.sum()) ** 2).sum() / w.sum())
                kf = np.abs(np.mod(ks[ik] + np.pi, 2 * np.pi) - np.pi)
                rows.append(dict(d=float(eps[ik]) - m0, ang=np.degrees(np.arctan2(min(kf), max(kf))), D=D,
                                 ex=peak_share(sq, rq), S=peak_share(*conv['S']), N=peak_share(*conv['N']),
                                 SN=peak_share(np.concatenate([conv['S'][0], conv['N'][0]]),
                                               np.concatenate([conv['S'][1], conv['N'][1]]))))
        if not rows:
            lines.append(f'== x = {x}: no data yet')
            continue
        g = lambda sel, key: np.array([q[key] for q in sel])
        lines.append(f'== x = {x}: {len(rows)} k')
        for name, sel in (('all k', rows), ('FS off-AN', [q for q in rows if abs(q['d']) < 0.5 and q['ang'] >= 15]),
                          ('FS antinode', [q for q in rows if abs(q['d']) < 0.5 and q['ang'] < 15])):
            if not sel:
                continue
            rho = spearmanr(g(sel, 'ex'), g(sel, 'SN')).correlation if len(sel) > 3 else np.nan
            rhoD = spearmanr(g(sel, 'ex'), g(sel, 'D')).correlation if len(sel) > 3 else np.nan
            lines.append(f'   {name:12s} n={len(sel):3d} peak share: exact {np.nanmedian(g(sel, "ex")):.2f}  conv spin '
                         f'{np.nanmedian(g(sel, "S")):.2f} charge {np.nanmedian(g(sel, "N")):.2f} both {np.nanmedian(g(sel, "SN")):.2f}'
                         f' | rank corr exact vs conv {rho:+.2f}, vs D(k) {rhoD:+.2f} | median D {np.median(g(sel, "D")):.2f}t')
    text = '\n'.join(lines)
    print(text)
    with open('results/spinq_conv.txt', 'w') as fh:
        fh.write(text + '\n')


if __name__ == '__main__':
    main()
