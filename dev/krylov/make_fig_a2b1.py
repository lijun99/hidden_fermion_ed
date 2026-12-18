"""Level a_2(k) of xi_2 and the coupling b_1^2(k) of qtilde to xi_2 against eps_k (U = 8t), from the continued fraction of G_c.
python dev/krylov/make_fig_a2b1.py  -> results/krylov/fig_a2b1.{pdf,png}, fig_a2b1_data.txt
"""
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from kr_util import RES, OUT  # noqa: E402
from analyze_cf import lanczos_measure
from analyze_compress_nb import merge_spin0, poles
from make_figs import C, INK, INK2

OUT = OUT + '/'
A4, A18, S16 = RES + '/ed2d_allk/L1_4_0_L2_0_4_', RES + '/ed2d18/L1_4_2_L2_m1_4_', RES + '/ed2d_scan/L1_4_1_L2_0_4_'
T = '_tAA1_tAB1_tBB1_U8_'
cols = [
    ('x = 0', [A4 + 'bc+1+1' + T + 'n8', A18 + 'bc+1m1' + T + 'n9', A18 + 'bcm1+1' + T + 'n9',
               A18 + 'bc+1m1_tpm0.3' + T + 'n9', S16 + 'bc+1+1_tpm0.3' + T + 'n8']),
    ('x = 1/9, 1/8', [A4 + 'bc+1+1' + T + 'n7'] + [A18 + b + T + 'n8' for b in ('bc+1+1', 'bc+1m1', 'bcm1+1', 'bcm1m1')]
     + [RES + '/ed2d_scan/L1_4_0_L2_0_4_bc+1+1_tpm0.3' + T + 'n7']
     + [A18 + b + '_tpm0.3' + T + 'n8' for b in ('bc+1+1', 'bcm1+1', 'bcm1m1')]),
    ('x = 2/9, 1/3, 3/8', [A18 + 'bc+1+1' + T + 'n7', A18 + 'bc+1m1' + T + 'n6', S16 + 'bc+1+1' + T + 'n5',
                           A18 + 'bc+1+1_tpm0.3' + T + 'n7', A18 + 'bc+1m1_tpm0.3' + T + 'n6', S16 + 'bc+1+1_tpm0.3' + T + 'n5']),
]
MK = {'L1_4_0': ('o', '4×4'), 'L1_4_2': ('s', '18-site'), 'L1_4_1': ('D', 'sheared 16')}


def points(fn):
    r = merge_spin0(fn + '.npz')
    out = []
    for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
        a, b = lanczos_measure(*poles(r, ik, 'c'))
        out.append((float(r['eps'][ik]), a[1], a[2], b[1] ** 2))
    return r, np.array(out)


fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True, sharey='row')
e = np.linspace(-4.6, 4.6, 2)
lines = ['# run x tp | per k: eps_k a1 a2 b1^2 (energies from mu, units of t)']
seen = set()
for j, (title, runs) in enumerate(cols):
    ax, bx = axs[0, j], axs[1, j]
    ax.plot(e, e, color=INK2, lw=0.7, ls='--', zorder=1)
    ax.axhline(0, color=INK2, lw=0.5, zorder=1)
    xs = set()
    for fn in runs:
        r, P = points(fn)
        tp = 'tpm0.3' in fn
        mk, lab = MK[fn.split('/')[-1][:6]]
        col = C[1] if tp else C[0]
        x = 1 - float(r['n']); xs.add(round(x, 3))
        key = (lab, tp)
        L = f"{lab}, t′ = {'−0.3' if tp else '0'}" if key not in seen else None
        seen.add(key)
        kw = dict(ls='none', ms=4.2, mew=0.8, zorder=3)
        ax.plot(P[:, 0], P[:, 1], mk, color='#b9b8b2', ms=3, ls='none', mew=0, zorder=2)
        ax.plot(P[:, 0], P[:, 2], mk, color=col, mfc='none' if tp else col, mec=col if tp else 'white', label=L, **kw)
        bx.plot(P[:, 0], P[:, 3], mk, color=col, mfc='none' if tp else col, mec=col if tp else 'white', **kw)
        lines.append(f'{fn.split("/")[-1]} x={x:.3f} tp={-0.3 if tp else 0}')
        lines += [f'  {p[0]:7.3f} {p[1]:7.3f} {p[2]:7.3f} {p[3]:7.3f}' for p in P]
    bx.axhline(16 * (1 - min(xs) ** 2) if j == 0 else 16, color=INK2, lw=0.7, ls=':', zorder=1)
    ax.set_title(title, fontsize=9, loc='left', color=INK)
    bx.set_xlabel(r'$\varepsilon_{\mathbf{k}}/t$')
axs[0, 0].plot([], [], 'o', color='#b9b8b2', ms=3, mew=0, label=r'$a_1=\varepsilon_{\tilde q}$ (ref.)')
axs[0, 0].plot([], [], color=INK2, lw=0.7, ls='--', label=r'$+\varepsilon_{\mathbf{k}}$')
axs[1, 0].plot([], [], color=INK2, lw=0.7, ls=':', label=r'$V^2=b_0^2\approx16t^2$')
axs[0, 0].set_ylabel(r'$(a_2-\mu)/t$')
axs[1, 0].set_ylabel(r'$b_1^2/t^2$')
axs[0, 0].set_ylim(-6, 9)
axs[0, 0].set_xticks([-4, -2, 0, 2, 4])
axs[1, 0].set_ylim(0, 29)
h, l = [], []
for a in axs.flat:
    for hh, ll in zip(*a.get_legend_handles_labels()):
        if ll not in l:
            h.append(hh); l.append(ll)
fig.legend(h, l, loc='lower center', ncol=5, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.06))
axs[1, 2].text(0.97, 0.04, 'U = 8t', transform=axs[1, 2].transAxes, ha='right', va='bottom', fontsize=7, color=INK2)
fig.tight_layout(h_pad=0.5, w_pad=0.4)
for ext in ('pdf', 'png'):
    fig.savefig(OUT + f'fig_a2b1.{ext}', bbox_inches='tight', dpi=200)
open(OUT + 'fig_a2b1_data.txt', 'w').write('\n'.join(lines) + '\n')
