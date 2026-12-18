"""Fermi-level amplitude ratio rho_F = u_d/u_e (Zhu-Zhu frame angle) and the purity of a single fixed (e, d) frame.

For every dominant pole with |omega| < wmax, rho = sign(C) sqrt(Z_d/Z_e). Part 1: x = 1/8 twisted 4x4 grids only (the periodic
4x4 run is open-shell at x = 1/8 and is excluded), ground states with Ritz gap (first excitation in the ground-state sector)
below gmin dropped; gmin = 0.02 and 0.05. Part 2: closed-shell clusters of the doping / t' / U scan (results/ed2d_scan,
results/ed2d18), every k.
In the frame g = rho0 e + d, gbar = rho0 e - d (Zhu & Zhu, PRB 87, 085120, Eq. B1) a pole with ratio rho has
C_g = (Z_g - Z_gbar)/(Z_g + Z_gbar) = 2x/(1 + x^2), x = rho/rho0; |C_g| = 1 means Z_g Z_gbar = 0 (pure).
Also reports rho vs Fermi-surface angle (0 = antinode, 45 deg = node) and removal vs addition.
Output: results/rhoF_redo.txt
"""
import glob

import numpy as np

from ed2d import composition

MODELS = (('Hubbard U=8', 'tAB1_tBB1_U8'),)


def poles(files, wmax=0.3, gmin=0.0):
    rows = []
    for fn in files:
        r = dict(np.load(fn))
        if float(r['ritz_gap']) < gmin:
            continue
        for side in 'mp':
            for ik in r[f'ks_{side}']:
                c = composition(r, side, int(ik), pick='dominant')
                if abs(c['omega']) > wmax or 'rho' not in c:
                    continue
                kf = np.abs(np.mod(r['ks'][ik] + np.pi, 2 * np.pi) - np.pi)
                rows.append((np.degrees(np.arctan2(min(kf), max(kf))), side == 'p', c['omega'], c['rho']))
    return np.array(rows)


def summary(lines, name, P):
    ang, add, w, rho = P.T
    r0 = np.median(rho)
    x = rho / r0
    Cg = 2 * x / (1 + x ** 2)
    lines.append(f'{name}: {len(P)} poles; rho_F = {rho.mean():.3f} +- {rho.std():.3f} '
                     f'(removal {rho[add == 0].mean():.3f}, addition {rho[add == 1].mean():.3f}); corr(rho, |omega|) = '
                     f'{np.corrcoef(rho, np.abs(w))[0, 1]:+.2f}')
    for lo, hi in ((0, 15), (15, 30), (30, 45.1)):
        s = (ang >= lo) & (ang < hi)
        if s.any():
            lines.append(f'    FS angle {lo:2.0f}-{hi:2.0f} deg: n = {s.sum():2d}  rho = {rho[s].mean():.3f} +- {rho[s].std():.3f}')
    lines.append(f'    fixed frame rho0 = {r0:.3f}: |C_g| median {np.median(Cg):.4f}, min {Cg.min():.4f}; '
                     f'(c, q) frame |C| median {np.median(np.abs(2 * rho / (1 + rho ** 2))):.4f}')


def main():
    lines = [__doc__.strip().splitlines()[0], '']
    for gmin in (0.02, 0.05):
        lines.append(f'== Part 1: x = 1/8, twisted 4x4 only, Ritz gap >= {gmin:g}')
        for name, tag in MODELS:
            files = sorted(glob.glob(f'results/ed2d/L1_4_0_L2_0_4_tw*_tAA1_{tag}_n7.npz'))
            P = poles(files, gmin=gmin)
            n = sum(float(np.load(f)['ritz_gap']) >= gmin for f in files)
            summary(lines, f'{name} ({n}/{len(files)} twists)', P)
        lines.append('')
    lines.append('== Part 2: scan clusters, gap-edge poles (removal and addition pole nearest E_F; dominant pole per k)')
    lines.append(f'  {"cluster":44s} {"w_rem":>7s} {"rho_rem":>7s} {"w_add":>7s} {"rho_add":>7s}   {"rho(|w|<0.5) mean +- sd (n)":>28s}')
    for fn in sorted(glob.glob('results/ed2d_scan/*.npz')) + sorted(glob.glob('results/ed2d18/*.npz')):
        r = np.load(fn)
        if float(r['n']) == 1.0:
            continue
        tag = (f"{len(r['ks'])}s {'tw' if bool(r['twisted']) else 'bc' + ''.join('%+d' % b for b in r['bc'])} "
               f"U{float(r['U']):g} t'{float(r['tp']):g} x={1 - float(r['n']):.3f} gap={float(r['ritz_gap']):.3f}")
        P = poles([fn], wmax=3.0)
        if not len(P):
            continue
        ang, add, w, rho = P.T
        rem, ad = np.where(add == 0)[0], np.where(add == 1)[0]
        i, j = rem[np.argmin(np.abs(w[rem]))], ad[np.argmin(np.abs(w[ad]))]
        m = np.abs(w) < 0.5
        lines.append(f'  {tag:44s} {w[i]:+7.3f} {rho[i]:7.3f} {w[j]:+7.3f} {rho[j]:7.3f}   '
                     f'{rho[m].mean() if m.any() else np.nan:10.3f} +- {rho[m].std() if m.any() else np.nan:.3f} ({m.sum()})')
    txt = '\n'.join(lines)
    print(txt)
    with open('results/rhoF_redo.txt', 'w') as fh:
        fh.write(txt + '\n')


if __name__ == '__main__':
    main()
