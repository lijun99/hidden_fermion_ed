"""Operator content of the Mott and pseudogap poles (paper Fig. fig:content, values of Table tab:content).

Bars: twisted 4x4 cluster, twist (1/3, 1/3), t' = -0.3t, k = (0.08, -0.92) pi: the Mott pole (x = 0) and the antinodal pseudogap
pole (x = 1/8). Diamonds: 18-site cluster, k = (pi, 0): x = 0, t' = -0.3t, bc (+,-) and x = 1/9, t' = 0, bc (+,-) (columns that
cluster lacks are left out). Content = fraction of the normalized pole operator in each span (results/pole_fields_content.txt and
the split-electron analysis behind Table tab:content). The spin and charge bars are alternatives (each channel added alone to
{e, d}), not nested; the other composite bars are nested.
  python python/make_fig_content.py        (run from the repository root; writes figures/fig_content.{pdf,png})
"""
import numpy as np
import matplotlib.pyplot as plt

from make_figs import C, INK, INK2, save

COLS = ['on\nsite', '$+z_{\\mathbf{Q}},$\n$f_{\\mathbf{Q}}$', 'spin', 'charge', 'two-\nsite', 'three-\nsite',
        '$q_{\\rm s}$', '$e,d,$\n$q_{\\rm s}$']
GAP_AFTER = (1, 3, 5)          # visual gaps: after +chi_Q, after the spin/charge alternatives, before the split-electron pair
NAN = np.nan
ROWS = {  # label: (color index, marker, values in COLS order)
    'Mott, $4\\times4$, $x=0$':  (0, 'bar', [0.43, 0.81, 0.99, 0.98, 0.99, NAN, 0.86, 0.98]),
    'pseudogap, $4\\times4$, $x=1/8$':  (1, 'bar', [0.04, 0.39, 0.91, 0.87, 0.92, 0.95, 0.55, 0.87]),
    'Mott, 18 sites, $x=0$':  (0, 'D', [0.40, NAN, NAN, NAN, NAN, NAN, 0.80, 0.93]),
    'pseudogap, 18 sites, $x=1/9$':  (1, 'D', [0.06, NAN, 0.94, 0.91, 0.96, 0.97, 0.61, 0.90]),
}


def main():
    x = np.arange(len(COLS), dtype=float)
    for g in GAP_AFTER:
        x[g + 1:] += 0.22
    w = 0.38
    handles = {}
    fig, ax = plt.subplots(figsize=(3.4, 2.45))
    ax.grid(axis='x', visible=False)
    for lab, (ci, kind, v) in ROWS.items():
        v = np.array(v)
        off = -w / 2 if ci == 0 else w / 2
        m = np.isfinite(v)
        if kind == 'bar':
            handles[lab] = ax.bar(x[m] + off, v[m], width=w - 0.04, color=C[ci], label=lab, zorder=2, edgecolor='white', linewidth=0.6)
        else:
            handles[lab] = ax.scatter(x[m] + off, v[m], marker='D', s=22, facecolor='white', edgecolor=C[ci], linewidth=1.3, zorder=3,
                       label=lab)
    ax.text(x[5] - w / 2, 0.03, 'n/a', ha='center', va='bottom', fontsize=6, color=INK2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(COLS, fontsize=6.5, linespacing=1.0)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylabel('content of the pole operator')
    ax.legend(list(handles.values()), list(handles.keys()), fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.0),
              ncol=2, handlelength=1.2, columnspacing=1.0)
    save(fig, 'fig_content')


if __name__ == '__main__':
    main()
