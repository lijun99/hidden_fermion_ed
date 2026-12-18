"""Spin / charge / pair content of the hidden-fermion self-energy Sigma_qt, from dev/chi_channels.py runs.

Per k: the tail (n >= 2) of the stored chain gives the poles s_j (from mu) and residues r_j = b_1^2 y_j(0)^2 of Sigma_qt; the
channel amplitudes A_aj = sum_{n>=2} y_j(n) <u_a|l_n> (a = S, N) and A_Pj = kappa y_j(0) - A_Sj - A_Nj add up to kappa y_j(0).
Channel fraction of pole j: f_aj = Re[conj(kappa y_j(0)) A_aj] / |kappa y_j(0)|^2 (sums to 1; interference can push one
channel outside [0, 1]). Reported per group of k (all k; Fermi surface |eps - mu0| < 0.5t off the antinode, angle >= 15 deg;
Fermi-surface antinode) as medians over k of
  static      Re <u_a|l_2> / kappa          share of chi itself
  window      residue-weighted f_a over |s| < 1.5t
  slope       f_a weighted by r_j / (s_j^2 + w0^2), w0 = 0.3t (the poles that make the low-energy slope)
and the coherence of the total and of the spin-only part (r_j f_Sj clipped at 0): w15 (largest-pole share in the window), PR.
Odd N: the two spin sectors (n7_6 and n6_7) are pooled as separate samples, and so are the momentum classes of a degenerate
ground state (chi_channels.py keys _g<j>).
  python dev/analyze_chi_channels.py [results/chi_channels/*.npz]   -> results/chi_channels.txt
"""
import glob
import os
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal

_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
W0, WIN = 0.3, 1.5


def mu0(n, tp, L=400):
    """Non-interacting chemical potential at density n (electrons per site) on an L x L grid."""
    k = 2 * np.pi * np.arange(L) / L
    kx, ky = np.meshgrid(k, k)
    e = np.sort((-2 * (np.cos(kx) + np.cos(ky)) - 4 * tp * np.cos(kx) * np.cos(ky)).ravel())
    m = int(round(n / 2 * e.size))
    return 0.5 * (e[m - 1] + e[m])


def coherence(s, r):
    win = np.abs(s) < WIN
    w15 = r[win].max() / r[win].sum() if win.any() and r[win].sum() > 0 else np.nan
    c = r / (s ** 2 + W0 ** 2)
    return w15, c.sum() ** 2 / (c ** 2).sum() if (c ** 2).sum() > 0 else np.nan


def k_rows(fn):
    z = np.load(fn)
    mu, U, n, tp = float(z['mu']), float(z['U']), float(z['n']), float(z['tp'])
    m0 = mu0(n, tp)
    chans = list(z['chans'])
    nc = int(z['ncomp']) if 'ncomp' in z.files else 1
    if nc > 1 and not np.allclose(z['comp_w'], z['comp_w'][0]):
        print(f'  WARNING {os.path.basename(fn)}: unequal class weights {z["comp_w"]} pooled as equal samples')
    rows = []
    for ik, x in [(ik, x) for x in ([''] if nc == 1 else [f'_g{j}' for j in range(nc)]) for ik in z['kidx']]:
        al, be, ov, kap = z[f'al_{ik}{x}'], z[f'be_{ik}{x}'], z[f'ov_{ik}{x}'], float(z[f'kappa_{ik}{x}'])
        ev, Y = eigh_tridiagonal(al[2:], be[2:])
        s = ev - mu
        y0 = Y[0]
        r = be[1] ** 2 * y0 ** 2
        A = {c: Y.T @ ov[j, 2:len(al)] for j, c in enumerate(chans)}          # amplitudes per pole
        tot = kap * y0
        if 'P' not in A:
            A['P'] = tot - A['S'] - A['N']
        den = np.abs(tot) ** 2
        ok = den > 1e-14 * den.max()
        f = {c: np.where(ok, np.real(np.conj(tot) * A[c]) / np.where(ok, den, 1), 0.0) for c in 'SNP'}
        win = np.abs(s) < WIN
        slope = r / (s ** 2 + W0 ** 2)
        row = dict(d=float(z['eps'][ik]) - m0, w15=coherence(s, r)[0], PR=coherence(s, r)[1],
                   static={c: np.real(ov[chans.index(c), 2]) / kap if c in chans else np.nan for c in 'SNP'},
                   window={c: (r[win] * f[c][win]).sum() / r[win].sum() if r[win].sum() > 0 else np.nan for c in 'SNP'},
                   slope={c: (slope * f[c]).sum() / slope.sum() for c in 'SNP'})
        if 'P' not in chans:
            row['static']['P'] = 1 - row['static']['S'] - row['static']['N']
        rS = r * np.clip(f['S'], 0, None)
        row['w15S'], row['PRS'] = coherence(s, rS)
        kf = np.abs(np.mod(z['ks'][ik] + np.pi, 2 * np.pi) - np.pi)
        row['ang'] = np.degrees(np.arctan2(min(kf), max(kf)))
        rows.append(row)
    return rows, float(z['ritz_gap'])


def summary(rows):
    med = lambda key, c=None: np.nanmedian([x[key][c] if c else x[key] for x in rows])
    out = f'n={len(rows):3d} | coherence w15 {med("w15"):.2f} PR {med("PR"):5.1f} | spin part w15 {med("w15S"):.2f} PR {med("PRS"):5.1f}'
    for key in ('static', 'window', 'slope'):
        out += f' | {key} S/N/P ' + '/'.join(f'{med(key, c):.2f}' for c in 'SNP')
    return out


def main():
    files = sys.argv[1:] or sorted(glob.glob('results/chi_channels/*.npz'))
    groups = {}
    for fn in files:
        tag = fn.rsplit('_n', 1)[1].replace('.npz', '')
        parts = [int(v) for v in tag.split('_')]
        ne = 2 * parts[0] if len(parts) == 1 else sum(parts)          # n7: 7 per spin; n7_6: 7 up + 6 down
        groups.setdefault(ne, []).append(fn)
    lines = [__doc__.strip().splitlines()[0], '']
    for ne in sorted(groups, reverse=True):
        x = 1 - ne / int(np.load(groups[ne][0])['N'])
        allr, used = [], []
        for fn in sorted(groups[ne]):
            rows, gap = k_rows(fn)
            name = os.path.basename(fn)
            if gap < 0.02:
                lines.append(f'  skip {name} (gap {gap:.3f})')
                continue
            allr += rows
            used.append(name)
        if not allr:
            continue
        fs = [r for r in allr if abs(r['d']) < 0.5]
        lines.append(f'== x = {x:.4f} ({len(used)} runs)')
        lines.append('   all k        ' + summary(allr))
        lines.append('   FS off-AN    ' + summary([r for r in fs if r['ang'] >= 15]))
        lines.append('   FS antinode  ' + summary([r for r in fs if r['ang'] < 15]))
    text = '\n'.join(lines)
    print(text)
    with open('results/chi_channels.txt', 'w') as fh:
        fh.write(text + '\n')


if __name__ == '__main__':
    main()
