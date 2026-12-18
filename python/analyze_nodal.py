"""Node-antinode contrast of the electron spectral weight at the Fermi level on twisted clusters (pseudogap diagnostic).

For momenta near the U = 0 Fermi surface (|eps_k - mu_0| < 0.5t, mu_0 at the cluster filling), A_c(k, 0) is
evaluated with Lorentzian broadening eta = 0.1t and 0.2t and averaged in three windows of the angle about Gamma
(axis = antinodal, diagonal = nodal; valid for hole- and electron-like Fermi surfaces): antinodal 0-15 deg, intermediate 15-30 deg, nodal 30-45 deg. Also listed: the mean occupation n_k and the slope
lam_c(w0 = 0.3t). On a finite cluster every k has a gap at mu; only the contrast between momenta is meaningful.
With --d4 the momenta of one twist per symmetry class are completed by the square group (4x4 runs).
  python python/analyze_nodal.py [--out results/nodal_antinodal.txt]
"""
import argparse
import glob

import numpy as np

from analyze_compress_nb import poles
from analyze_sigpole import sigma_poles

SETS = [  # (label, glob, t', filling per spin, complete by the square group)
    ("Hubbard U=8, t'=-0.3, twisted 4x4, x=1/8 (9 twists)",
     'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw*_tpm0.3_tAA1_tAB1_tBB1_U8_n7.npz', -0.3, 7 / 16, False),
    ("Hubbard U=8, t'=-0.3, sheared 16, x=1/8 (9 twists)",
     'results/ed2d_twpole/L1_4_1_L2_0_4_tw*_tpm0.3_tAA1_tAB1_tBB1_U8_n7.npz', -0.3, 7 / 16, False),
    ("Hubbard U=8, t'=0, sheared 16, x=1/8 (9 twists)",
     'results/ed2d_twpole/L1_4_1_L2_0_4_tw*_tAA1_tAB1_tBB1_U8_n7.npz', 0.0, 7 / 16, False),
]
WINDOWS = ((0, 15, 'antinodal 0-15'), (15, 30, 'mid 15-30'), (30, 46, 'nodal 30-45'))


def band(k, tp):
    return -2 * (np.cos(np.pi * k[0]) + np.cos(np.pi * k[1])) - 4 * tp * np.cos(np.pi * k[0]) * np.cos(np.pi * k[1])


def rows_for(pattern, tp, d4):
    rows = []
    for fn in sorted(f for f in glob.glob(pattern) if ('tpm' in f) == (tp != 0)):
        r = np.load(fn)
        for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
            P, W = poles(r, ik, 'c')
            W = W / W.sum()
            s, R = sigma_poles(P, W)
            base = dict(A1=(W * 0.1 / np.pi / (P ** 2 + 0.01)).sum(), A2=(W * 0.2 / np.pi / (P ** 2 + 0.04)).sum(),
                        nk=W[P < 0].sum(), lam=(R / (s ** 2 + 0.09)).sum())
            kx, ky = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            images = ([(kx, ky), (-kx, ky), (kx, -ky), (-kx, -ky), (ky, kx), (-ky, kx), (ky, -kx), (-ky, -kx)] if d4 else [(kx, ky)])
            rows += [dict(base, k=np.array(k)) for k in images]
    if d4:                                                   # drop duplicates created by the square group
        uniq = {}
        for x in rows:
            uniq.setdefault(tuple(np.round(np.mod(x['k'] + 1, 2) - 1, 4)), x)
        rows = list(uniq.values())
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/nodal_antinodal.txt')
    a = p.parse_args()
    g = np.linspace(-np.pi, np.pi, 801)
    KX, KY = np.meshgrid(g, g)
    lines = [__doc__.strip().splitlines()[0], '']
    for label, pattern, tp, fill, d4 in SETS:
        rows = rows_for(pattern, tp, d4)
        if not rows:
            continue
        mu0 = np.quantile(-2 * (np.cos(KX) + np.cos(KY)) - 4 * tp * np.cos(KX) * np.cos(KY), fill)
        lines.append(f'{label}: {len(rows)} momenta, mu_0 = {mu0:+.2f}')
        out = {}
        for x in rows:
            if abs(band(x['k'], tp) - mu0) >= 0.5:
                continue
            q = np.abs(x['k'])
            ang = np.degrees(np.arctan2(q[1], q[0]))      # angle about Gamma: 0/90 deg axis, 45 diagonal
            ang = min(ang, 90 - ang)
            for lo, hi, name in WINDOWS:
                if lo <= ang < hi:
                    out.setdefault(name, []).append(x)
        for lo, hi, name in WINDOWS:
            sel = out.get(name, [])
            if sel:
                m = lambda key: np.mean([x[key] for x in sel])
                lines.append(f'   {name:15s} n={len(sel):3d}  A_c(0) eta=0.1: {m("A1"):.3f}  eta=0.2: {m("A2"):.3f}  '
                             f'n_k {m("nk"):.2f}  lam_c {m("lam"):5.2f}')
        if out.get('antinodal 0-15') and out.get('nodal 30-45'):
            r1 = np.mean([x['A1'] for x in out['nodal 30-45']]) / np.mean([x['A1'] for x in out['antinodal 0-15']])
            r2 = np.mean([x['A2'] for x in out['nodal 30-45']]) / np.mean([x['A2'] for x in out['antinodal 0-15']])
            lines.append(f'   node / antinode A_c(0): {r1:.1f} (eta 0.1), {r2:.1f} (eta 0.2)')
        lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    with open(a.out, 'w') as fh:
        fh.write(txt + '\n')


if __name__ == '__main__':
    main()
