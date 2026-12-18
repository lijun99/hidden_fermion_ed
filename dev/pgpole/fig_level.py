"""Paper Fig. 6 (fig_level): the pseudogap pole as a two-level repulsion between q~ and phi.
(a) level scheme at the doped antinode (twisted 4x4, (1/3,1/3), x = 1/8, U = 8t, t' = -0.3t, k = (0.08,-0.92)pi), from the exact chain;
(b) three-level position s_LR against the exact pole s_1 for the 164 level-repulsion (class A) poles, antinodal ones highlighted;
(c) exact position s_1 against q~ weight w = R_1/V^2 for the same poles.
  python fig_level.py   (reads results/pgpole/rows_all.json; writes results/pgpole/fig_level.pdf/png)
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hubbard_levels as hl  # noqa: E402

C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']          # paper palette (make_figs.py), validated
INK, INK2, GRID = '#1f1f1e', '#5f5e58', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 1.6})


def hubbard_rows():
    import json
    rows = json.load(open(os.path.join(hl.OUT, 'rows_all.json')))
    for d in rows:
        k = np.abs(d['k'])
        d['an'] = d['tp'] < 0 and min(np.hypot(k[0] - 1, k[1]), np.hypot(k[0], k[1] - 1)) <= 0.2
    return [d for d in rows if d['s1'] > 0 and d['ephi'] > d['s1'] and d['Delta'] > 0]


def antinode_levels():
    fn = os.path.join(hl.REPO, 'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw0.3333_0.3333_tpm0.3_tAA1_tAB1_tBB1_U8_n7.npz')
    d = [r for r in hl.analyze(fn) if r['s1'] > 0][0]
    g = np.sqrt(d['g2'])
    bare = np.linalg.eigvalsh([[d['eq'], g], [g, d['ephi']]])
    dres = np.linalg.eigvalsh([[d['eq'] + d['B'], g], [g, d['ephi']]])
    return d, bare, dres


def panel_a(fig, spec):
    d, bare, dres = antinode_levels()
    sub = spec.subgridspec(2, 1, height_ratios=[1, 1.25], hspace=0.08)
    hi, lo = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    X0, X1, X2 = 0.0, 1.3, 2.6        # columns: bare, shifted (q~ raised by the static rest B of Sigma_q~), mixed
    hw = 0.32
    fs, fl = 7.5, 8.5                  # annotation and level-label font sizes

    def lev(ax, x, y, col, lw=2.2, ls='-'):
        ax.plot([x - hw, x + hw], [y, y], color=col, lw=lw, ls=ls, solid_capstyle='round', zorder=3)

    lev(hi, X0, d['eq'], C[0]); lev(lo, X0, d['ephi'], C[2])
    lev(hi, X1, d['eq'] + d['B'], C[0]); lev(lo, X1, d['ephi'], C[2])
    lev(hi, X2, dres[1], INK2); lev(lo, X2, dres[0], C[1])
    lev(lo, X2, bare[0], INK2, lw=1.0, ls=(0, (2, 1.5)))      # mixed without B (caption: dashed)
    hi.annotate('', xy=(X1 - 0.05, d['eq'] + d['B'] - 0.15), xytext=(X0 + 0.2, d['eq'] + 0.15),
                arrowprops=dict(arrowstyle='->', color=C[0], lw=0.9))
    hi.text((X0 + X1) / 2 + 0.2, (2 * d['eq'] + d['B']) / 2 - 0.3, f'$B={d["B"]:+.1f}t$', fontsize=fs, color=C[0],
            ha='left', va='center')
    lo.annotate('', xy=(X2 - 0.05, dres[0] + 0.05), xytext=(X1 + 0.25, d['ephi'] - 0.02),
                arrowprops=dict(arrowstyle='->', color=C[1], lw=0.9))
    lo.plot([X2 - hw, X2 + hw], [d['s1'], d['s1']], color=INK, lw=0.8, ls=(0, (1, 1.2)), zorder=4)
    hi.text(X0, d['eq'] + 0.25, r'$\varepsilon_{\tilde q}$', ha='center', fontsize=fl, color=C[0])
    hi.text(X1, d['eq'] + d['B'] + 0.25, r'$\varepsilon_{\tilde q}+B$', ha='center', fontsize=fl, color=C[0])
    lo.text(X0, d['ephi'] + 0.07, r'$\varepsilon_\varphi$', ha='center', fontsize=fl, color=C[2])
    lo.text(X1, d['ephi'] + 0.07, r'$\varepsilon_\varphi$', ha='center', fontsize=fl, color=C[2])
    lo.axhline(0, color=INK2, lw=0.7, zorder=1)
    lo.text(-0.55, 0.02, r'$\mu$', fontsize=fl, color=INK2, va='bottom')
    hi.set_ylim(3.0, 8.6); lo.set_ylim(-0.62, 0.9)
    for ax in (hi, lo):
        ax.set_xlim(-0.6, 3.15)
        ax.grid(False)
        ax.spines['bottom'].set_visible(ax is lo)
        ax.tick_params(axis='x', length=0)
    hi.set_xticks([]); lo.set_xticks([X0, X1, X2])
    lo.set_xticklabels(['bare', 'shifted', 'mixed'], fontsize=8)
    # break marks
    kw = dict(color=INK2, clip_on=False, lw=0.8)
    hi.plot([-0.65, -0.55], [3.0 - 0.05, 3.0 + 0.12], **kw)
    lo.plot([-0.65, -0.55], [0.9 - 0.04, 0.9 + 0.04], **kw)
    lo.set_ylabel(r'energy ($t$)', y=1.0)
    hi.set_title('(a) antinode, $x=1/8$', fontsize=9, loc='left')


def panel_b(ax, A):
    s1 = np.array([d['s1'] for d in A]); sl = np.array([d['sLR'] for d in A]); an = np.array([d['an'] for d in A])
    ax.plot([0, 0.7], [0, 0.7], color=INK2, lw=0.8, zorder=1)
    ax.scatter(s1[~an], sl[~an], s=12, color=C[0], edgecolor='white', linewidth=0.4, label='all', zorder=2)
    ax.scatter(s1[an], sl[an], s=20, marker='s', color=C[1], edgecolor='white', linewidth=0.4, label='antinode', zorder=3)
    ax.set_xlim(0, 0.7); ax.set_ylim(0, 0.7)
    ax.set_xlabel(r'exact pole $s_1$ ($t$)'); ax.set_ylabel(r'three-level $s_{\rm LR}$ ($t$)')
    ax.set_title(f'(b) {len(A)} poles', fontsize=9, loc='left')
    ax.legend(fontsize=7, loc='lower right', handletextpad=0.2)


def panel_c(ax, A):
    s1 = np.array([d['s1'] for d in A]); w = np.array([d['w'] for d in A]); an = np.array([d['an'] for d in A])
    ax.scatter(w[~an], s1[~an], s=12, color=C[0], edgecolor='white', linewidth=0.4, label='all', zorder=2)
    ax.scatter(w[an], s1[an], s=20, marker='s', color=C[1], edgecolor='white', linewidth=0.4, label='antinode', zorder=3)
    ax.set_xscale('log'); ax.set_ylim(0, 0.75)
    ax.set_xlabel(r'$\tilde q$ content $w=R_1/V^2$'); ax.set_ylabel(r'exact pole $s_1$ ($t$)')
    r = np.corrcoef(np.log(s1), np.log(w))[0, 1]
    ax.text(0.04, 0.97, f'corr$(\\ln s_1,\\ln w)={r:+.2f}$', transform=ax.transAxes, fontsize=6.5, color=INK2, va='top')
    ax.set_title('(c) position vs content', fontsize=9, loc='left')
    return r


def main():
    A = hubbard_rows()
    fig = plt.figure(figsize=(7.0, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.4, 1, 1.1], wspace=0.7)
    panel_a(fig, gs[0])
    panel_b(fig.add_subplot(gs[1]), A)
    r = panel_c(fig.add_subplot(gs[2]), A)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(hl.OUT, f'fig_level.{ext}'), bbox_inches='tight', dpi=220)
    print(len(A), 'class-A poles;', int(sum(d['an'] for d in A)), 'antinodal; corr(ln s1, ln w) =', round(r, 3))


if __name__ == '__main__':
    main()
