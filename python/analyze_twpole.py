"""Twist-pooled single-pole map of the doped self-energy: does the hot-k hidden-fermion pole survive twist averaging, and how
large is its k-space patch?

Sheared 16 (4,1)x(0,4), x = 1/8, U = 8, t' = 0 and -0.3, twists theta in {1/3, 1, 5/3}^2 pi (results/ed2d_twpole). The 3x3 twist
grid puts the 9 x 16 = 144 momenta on the reciprocal lattice of the 3x supercell (144 sites), so per-k functions f(k) can be
Fourier transformed to F(r) on that supercell. Per k (see analyze_sigpole): lam_c, f1, s1, R1, and the basis-free low-energy
self-energy weight Rlow(k) = sum_{|s_j| < Lam} R_j. "Hidden pole" k: f1 >= 0.6, |s1| < Lam, lam_c >= 3.
Range: share of the off-site |F(r)|^2 beyond |r| = 1 and |r| = 2 (minimal image), for eps_k (control), lam_c and Rlow.
  python python/analyze_twpole.py [--lam 0.5] [--w0 0.3] [--out results/twpole.txt] [--fig figures/fig_twpole]
"""
import argparse
import glob

import numpy as np

from analyze_compress_nb import poles
from analyze_sigpole import sigma_poles


def kdata(fn, w0, lam):
    r = np.load(fn)
    rows = []
    for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
        s, R = sigma_poles(*poles(r, ik, 'c'))
        c = R / (s ** 2 + w0 ** 2)
        j = int(np.argmax(c))
        rows.append(dict(k=r['ks'][ik].copy(), eps=float(r['eps'][ik]), lam=c.sum(), f1=c[j] / c.sum(), s1=s[j], R1=R[j],
                         Rlow=R[np.abs(s) < lam].sum(), gap=float(r['ritz_gap'])))
    return r, rows


def supercell_sites(A, n=3):
    """Minimal-image sites of the n x supercell of the cluster with lattice vectors A (rows)."""
    S = n * np.asarray(A, float)
    Si = np.linalg.inv(S)
    out = {}
    R = 3 * int(np.abs(S).max())
    for x in range(-R, R + 1):
        for y in range(-R, R + 1):
            v = np.array([x, y], float)
            f = v @ Si
            key = tuple(np.round(np.mod(f + 1e-9, 1.0), 6))
            if key not in out or v @ v < out[key] @ out[key]:
                out[key] = v
    return np.array(list(out.values()))


def range_share(ks, f, sites):
    F = (f[None, :] * np.exp(1j * sites @ ks.T)).mean(1)
    d = np.hypot(*sites.T)
    off = d > 1e-9
    tot = (np.abs(F[off]) ** 2).sum()
    return tuple((np.abs(F[d > rr + 1e-6]) ** 2).sum() / tot for rr in (1.0, 2.0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--w0', type=float, default=0.3)
    p.add_argument('--out', default='results/twpole.txt')
    p.add_argument('--fig', default='figures/fig_twpole')
    p.add_argument('--cluster', choices=['sh16', '4x4'], default='sh16')
    p.add_argument('--no-title', action='store_true', help='paper version: no figure title, panel titles without the t\' tag')
    p.add_argument('--tps', type=float, nargs='+', default=[0.0, -0.3], help="t' values (rows of the figure)")
    p.add_argument('--panels', nargs='+', choices=['lam', 'f1', 'wc'], default=['lam', 'f1', 'wc'],
                   help='columns of the figure (paper Fig. 5: lam f1)')
    a = p.parse_args()
    lines = [__doc__.strip().splitlines()[0], f'w0 = {a.w0:g}, low-energy window |s| < {a.lam:g}', '']
    models = {}
    for tp in a.tps:
        tag = f"t'={tp:g}"
        root = {'sh16': 'results/ed2d_twpole/L1_4_1_L2_0_4', '4x4': 'results/ed2d_tw4x4/L1_4_0_L2_0_4'}[a.cluster]
        pat = root + '_tw*_' + ('tpm0.3_' if tp else '') + 'tAA1_tAB1_tBB1_U8_n7.npz'     # Hubbard only, not the downfolded models
        files = sorted(f for f in glob.glob(pat) if ('tpm0.3' in f) == bool(tp))
        rows, A = [], None
        for fn in files:
            r, rs = kdata(fn, a.w0, a.lam)
            A = r['A']
            th = np.round(r['theta'] / np.pi, 2)
            h = max(rs, key=lambda x: x['lam'])
            lines.append(f'{tag:8s} twist ({th[0]:.2f},{th[1]:.2f}) gap {rs[0]["gap"]:.3f}{" (near-degenerate)" if rs[0]["gap"] < 0.03 else "":18s} '
                         f'hot k ({h["k"][0] / np.pi:+.2f},{h["k"][1] / np.pi:+.2f})pi lam_c {h["lam"]:5.2f} f1 {h["f1"]:.2f} '
                         f's1 {h["s1"]:+.2f} R1 {h["R1"]:.2f}')
            rows += rs
        ks = np.array([x['k'] for x in rows])
        get = lambda key: np.array([x[key] for x in rows])
        lam, f1, s1, R1, Rlow, eps = (get(k) for k in ('lam', 'f1', 's1', 'R1', 'Rlow', 'eps'))
        hp = (f1 >= 0.6) & (np.abs(s1) < a.lam) & (lam >= 3)
        sites = supercell_sites(A)
        lines.append(f'{tag}: {len(rows)} k ({len(files)} twists, {len(sites)}-site supercell). Hidden-pole k: {hp.sum()} '
                     f'({hp.mean():.1%} of BZ). lam_c-weighted <f1> = {np.average(f1, weights=lam):.2f}; '
                     f'Rlow: BZ mean {Rlow.mean():.3f}, max {Rlow.max():.2f}')
        lines.append('   hidden-pole k (k/pi, eps_k, lam_c, f1, s1, R1):')
        for i in np.argsort(-lam * hp)[:hp.sum()]:
            k = np.mod(ks[i] / np.pi + 1, 2) - 1
            lines.append(f'     ({k[0]:+.2f},{k[1]:+.2f}) {eps[i]:+5.2f} {lam[i]:6.2f} {f1[i]:.2f} {s1[i]:+.2f} {R1[i]:.2f}')
        lines.append('   off-site |F(r)|^2 share beyond |r| = 1, 2:  '
                     + '  '.join(f'{nm} {x[0]:.2f}/{x[1]:.2f}' for nm, x in
                                 (('eps_k', range_share(ks, eps, sites)), ('lam_c', range_share(ks, lam, sites)),
                                  ('Rlow', range_share(ks, Rlow, sites)))))
        lines.append('')
        models[tag] = (ks, lam, f1, Rlow, hp, s1)
    txt = '\n'.join(lines)
    print(txt)
    with open(a.out, 'w') as fh:
        fh.write(txt + '\n')
    if a.fig:
        plot(models, a.fig, a.lam, {'sh16': 'Sheared 16-site', '4x4': '4x4'}[a.cluster], title=not a.no_title,
             panels=a.panels)


def plot(models, out, lam_win, cluster='Sheared 16-site', title=True, panels=('lam', 'f1', 'wc')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(models), len(panels), figsize=(3.5 * len(panels), 3.3 * len(models)), constrained_layout=True,
                            squeeze=False)
    g = np.linspace(-1, 1, 401)
    KX, KY = np.meshgrid(g * np.pi, g * np.pi)
    for row, (tag, (ks, lam, f1, Rlow, hp, s1)) in enumerate(models.items()):
        tp = -0.3 if '-0.3' in tag else 0.0
        e0 = -2 * (np.cos(KX) + np.cos(KY)) - 4 * tp * np.cos(KX) * np.cos(KY)
        mu0 = np.quantile(e0, 0.4375)
        k = np.mod(ks / np.pi + 1, 2) - 1
        # raw momenta only: the sheared cluster has inversion but no mirror or C4 symmetry, so nothing is symmetrized
        spec = {'lam': (lam, r'$\lambda_c(w_0{=}0.3t)$', 'Blues', None),
                'f1': (f1, r'single-pole share $f_1$', 'Purples', 1.0),
                'wc': (Rlow, rf'$W_c({lam_win:g}t)$', 'Oranges', None)}
        for col, name in enumerate(panels):
            vals, ptitle, cmap, vmax = spec[name]
            ax = axs[row, col]
            v = vals
            sc = ax.scatter(k[:, 0], k[:, 1], c=v, cmap=cmap, vmin=0, vmax=vmax, s=34, marker='s', linewidths=0)
            ax.contour(g, g, e0, levels=[mu0], colors='#666666', linewidths=0.8, linestyles='--')
            if name == 'f1':
                h = hp
                ax.scatter(k[h, 0], k[h, 1], facecolors='none', edgecolors='#eb6834', s=60, marker='o', linewidths=1.2)
            ax.set_xlim(-1, 1), ax.set_ylim(-1, 1), ax.set_aspect('equal')
            ax.set_xticks([-1, 0, 1]), ax.set_yticks([-1, 0, 1])
            ax.set_title(f'{tag}: {ptitle}' if title else ptitle, fontsize=10)
            if row == len(models) - 1:
                ax.set_xlabel(r'$k_x/\pi$')
            if col == 0:
                ax.set_ylabel(r'$k_y/\pi$')
            fig.colorbar(sc, ax=ax, shrink=0.85)
    if title:
        fig.suptitle(f'{cluster}, x = 1/8, U = 8, 9 twists (raw momenta, no symmetrization); dashed: U = 0 Fermi surface; '
                     'circles: hidden-pole k', fontsize=10)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=150)


if __name__ == '__main__':
    main()
