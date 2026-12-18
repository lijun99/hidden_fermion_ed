"""Brillouin-zone maps of the gap-edge spectral weight of the electron c and of the hidden fermion q = c(2n_sbar - 1).

Z_o(k) = weight of A_o(k, w) (normalized, removal + addition) in |w| < edge + Lam, where edge is the cluster's gap edge (smallest
|w| of a pole with weight) and Lam = 0.5t, i.e. the weight in the lowest-lying excitations. Columns: Z_c, Z_q (same color scale per
row), and Z_q/Z_c on a log scale (diverging, neutral at 1). Circles: momenta with a strong low-energy self-energy, lam_c(w0=0.3) > 4.
Only runs that store the q channel (scan, 18-site and one-hole runs). Raw cluster momenta, no symmetrization.
  python python/make_fig_zq.py [--lam 0.5] [--out figures/fig_zqzc]
"""
import argparse

import numpy as np

from analyze_compress_nb import merge_spin0, poles
from analyze_sigpole import sigma_poles

RUNS_4X4 = [('twisted 4x4, x = 1/8 (9 twists)', sorted(__import__('glob').glob('results/ed2d_tw4x4q/*_n7.npz')), -0.3)]
# The 3x3 twist grid on the 4x4 has 3 square-group classes; one twist per class was run and the momenta are completed with the
# 8 operations of the square group (exact: the c-only runs give identical numbers within a class).

RUNS = [  # (label, files pooled on one map, t')
    ('sheared 16, x = 0', ['results/ed2d_scan/L1_4_1_L2_0_4_bc+1+1_tpm0.3_tAA1_tAB1_tBB1_U8_n8.npz'], -0.3),
    ('sheared 16, x = 1/16 (one hole)', ['results/ed2d_nbscan/L1_4_1_L2_0_4_tw0.1300_0.2900_tpm0.3_tAA1_tAB1_tBB1_U8_n8_7_s0.npz'], -0.3),
    ('sheared 16, x = 1/8', ['results/ed2d_scan/L1_4_1_L2_0_4_bcm1+1_tpm0.3_tAA1_tAB1_tBB1_U8_n7.npz'], -0.3),
    ('18 sites, x = 1/9 (2 b.c.)', ['results/ed2d18/L1_4_2_L2_m1_4_bc+1m1_tAA1_tAB1_tBB1_U8_n8.npz',
                                    'results/ed2d18/L1_4_2_L2_m1_4_bcm1+1_tAA1_tAB1_tBB1_U8_n8.npz'], 0.0),
]


def d4(rows):
    out, seen = [], set()
    for x in rows:
        kx, ky = x['k']
        for k in ((kx, ky), (-kx, ky), (kx, -ky), (-kx, -ky), (ky, kx), (-ky, kx), (ky, -kx), (-ky, -kx)):
            k = np.mod(np.array(k) + 1, 2) - 1
            key = tuple(np.round(k, 4))
            if key not in seen:
                seen.add(key)
                out.append(dict(x, k=k))
    return out


def run_data(files, lam, w0=0.3, eta=0.1):
    """Per k: gap-edge weights zc, zq; slope lam; and A_c(0), A_q(0) with Lorentzian eta. Since c = e + d, q = d - e and
    G_ed = G_de, A_de(w) = [A_c(w) - A_q(w)]/4 exactly: its sign at w = 0 is the frame-independent e-d interference sign."""
    rows = []
    for fn in files:
        r = merge_spin0(fn)
        ks = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
        data = [(ik, poles(r, ik, 'c'), poles(r, ik, 'q')) for ik in ks]
        edge = min(np.abs(Pc[Wc > 1e-6 * Wc.sum()]).min() for _, (Pc, Wc), _ in data)
        for ik, (Pc, Wc), (Pq, Wq) in data:
            Wc, Wq = Wc / Wc.sum(), Wq / Wq.sum()
            s, R = sigma_poles(Pc, Wc)
            rows.append(dict(k=np.mod(r['ks'][ik] / np.pi + 1, 2) - 1, zc=Wc[np.abs(Pc) < edge + lam].sum(),
                             zq=Wq[np.abs(Pq) < edge + lam].sum(), lam=(R / (s ** 2 + w0 ** 2)).sum(), edge=edge,
                             Ac0=(Wc * eta / np.pi / (Pc ** 2 + eta ** 2)).sum(), Aq0=(Wq * eta / np.pi / (Pq ** 2 + eta ** 2)).sum()))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--out', default='figures/fig_zqzc')
    p.add_argument('--no-title', action='store_true', help='paper version: no figure title or row label')
    p.add_argument('--tw4x4', action='store_true', help='twisted 4x4 c+q runs, completed by the square group')
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    div = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#f2f2f2', '#eb6834'])     # c-dominated <- 1 -> q-dominated
    g = np.linspace(-1, 1, 401)
    KX, KY = np.meshgrid(g * np.pi, g * np.pi)
    runs = RUNS_4X4 if a.tw4x4 else RUNS
    fig, axs = plt.subplots(len(runs), 3, figsize=(10.2, 3.3 * len(runs)), constrained_layout=True, squeeze=False)
    lines = [__doc__.strip().splitlines()[0], '']
    for row, (label, files, tp) in enumerate(runs):
        d = run_data(files, a.lam)
        if a.tw4x4:
            d = d4(d)
        k = np.array([x['k'] for x in d])
        zc, zq, lam = (np.array([x[key] for x in d]) for key in ('zc', 'zq', 'lam'))
        nfill = {'x = 0': 0.5, 'x = 1/16': 15 / 32, 'x = 1/8': 7 / 16, 'x = 1/9': 4 / 9}
        frac = next(v for key, v in nfill.items() if key in label)
        e0 = -2 * (np.cos(KX) + np.cos(KY)) - 4 * tp * np.cos(KX) * np.cos(KY)
        mu0 = np.quantile(e0, frac)
        hot = lam > 4
        ms = 42 if a.tw4x4 else 150
        vmax = max(zc.max(), zq.max())
        ratio = np.clip(zq / np.maximum(zc, 1e-4), 1e-2, 1e2)
        ok = zc + zq > 0.01                                   # ratio only where there is weight
        panels = ((zc, 'Blues', None, rf'$Z_c$ (within gap edge + {a.lam:g}$t$)'), (zq, 'Purples', None, r'$Z_q$'),
                  (np.log10(ratio), div, TwoSlopeNorm(0.0, -1.5, 1.5), r'$\log_{10}(Z_q/Z_c)$'))
        for col, (v, cmap, norm, title) in enumerate(panels):
            ax = axs[row, col]
            m = ok if col == 2 else np.ones(len(v), bool)
            kw = dict(norm=norm) if norm else dict(vmin=0, vmax=vmax)
            sc = ax.scatter(k[m, 0], k[m, 1], c=v[m], cmap=cmap, s=ms, marker='s', linewidths=0.4, edgecolors='#999999', **kw)
            if col == 2 and (~ok).any():
                ax.scatter(k[~ok, 0], k[~ok, 1], s=ms, marker='s', facecolors='none', edgecolors='#cccccc', linewidths=0.6)
            ax.scatter(k[hot, 0], k[hot, 1], s=2.2 * ms, marker='o', facecolors='none', edgecolors='#1a1a1a', linewidths=1.1)
            ax.contour(g, g, e0, levels=[mu0], colors='#666666', linewidths=0.8, linestyles='--')
            ax.set_xlim(-1.1, 1.1), ax.set_ylim(-1.1, 1.1), ax.set_aspect('equal')
            ax.set_xticks([-1, 0, 1]), ax.set_yticks([-1, 0, 1])
            if row == 0:
                ax.set_title(title, fontsize=10)
            if row == len(runs) - 1:
                ax.set_xlabel(r'$k_x/\pi$')
            if col == 0:
                ax.set_ylabel(r'$k_y/\pi$' if a.no_title else label.replace(', ', '\n') + '\n' + r'$k_y/\pi$', fontsize=9)
            cb = fig.colorbar(sc, ax=ax, shrink=0.85)
            if col == 2:
                cb.set_ticks([-1.5, -1, 0, 1, 1.5])
        lines.append(f'{label} (t\' = {tp:g}, edge {d[0]["edge"]:.2f}): sum Z_c {zc.sum():.2f}, sum Z_q {zq.sum():.2f}; hot k (lam_c > 4): '
                     f'{hot.sum()}, Z_q/Z_c median {np.median(ratio[hot & ok]) if (hot & ok).any() else float("nan"):.2f} '
                     f'vs {np.median(ratio[~hot & ok]):.2f} elsewhere')
        Ac0, Aq0 = (np.array([x[key] for x in d]) for key in ('Ac0', 'Aq0'))
        ade = (Ac0 - Aq0) / 4
        i = int(np.argmax(lam))
        lines.append(f'   A_de(0) = (A_c(0) - A_q(0))/4, eta = 0.1: negative at {np.sum(ade < 0)} of {len(d)} k '
                     f'(hot k: {np.sum(ade[hot] < 0)} of {hot.sum()}); at the hottest k ({k[i, 0]:+.2f},{k[i, 1]:+.2f}): '
                     f'A_c(0) {Ac0[i]:.3f}, A_q(0) {Aq0[i]:.3f}; where negative: max A_c(0) '
                     f'{Ac0[ade < 0].max() if (ade < 0).any() else 0:.3f}, max A_q(0) {Aq0[ade < 0].max() if (ade < 0).any() else 0:.3f} '
                     f'(zone max A_c(0) {Ac0.max():.3f})')
    if not a.no_title:
      fig.suptitle((r"$U=8t$, $t'=-0.3t$; 3 twist classes completed by the square group. Dashed" if a.tw4x4 else
                  r"$U=8t$; rows 1-3 $t'=-0.3t$, row 4 $t'=0$. Dashed")
                 + r": $U=0$ Fermi surface; circles: $\lambda_c(w_0{=}0.3t)>4$; "
                 r'open squares: no gap-edge weight', fontsize=9)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=150)
    txt = '\n'.join(lines)
    print(txt)
    with open('results/zqzc_bz' + ('_4x4' if a.tw4x4 else '') + '.txt', 'w') as fh:
        fh.write(txt + '\n')


if __name__ == '__main__':
    main()
