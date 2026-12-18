"""Coherence of the low-energy electron self-energy across doping (U = 8t, t' = -0.3t).

Per k, the exact pole decomposition of Sigma_c (analyze_sigpole.sigma_poles, from the continued fraction of the electron
spectrum). Two measures, as medians over all k of a run (or of all twists of a doping):
  w15  largest residue / total residue among the poles with |s - mu| < 1.5t (Sec. IV.B; 1 = one coherent pole)
  PR   participation ratio of the contributions c_j = R_j/(s_j^2 + w0^2) to the low-energy slope, w0 = 0.3t (1 = one pole)
Clusters: sheared 16 (boundary condition (-1,+1); x = 0 and 3/8 periodic), twisted 4x4 (every twist in
results/ed2d_tw4x4 with many-body gap >= 0.02t: 3 symmetric twists at x = 1/16, 9 at 1/8, 8 of 9 at 3/16 and 1/4; x = 0
with boundary condition (+1,-1)), 18 sites (three boundary conditions at x = 1/9, all four at x = 2/9 and 1/3: ed2d_sym
runs of the K = 0 singlets, x = 2/9 bc (+1,-1), (-1,-1) and x = 1/3 bc (+1,+1), (-1,+1), and the T -> 0 average over the spin
multiplet where the ground state is one: triplet at x = 2/9 bc (+1,+1), (-1,+1), Sz sectors weighted 1:2; quintet at x = 1/3
bc (+1,-1), (-1,-1), 1:2:2; one common E0 and mu), 20 sites (tilted (4,2)x(-2,4), ed2d_sym, kind c only, all three
inequivalent boundary conditions at x = 1/5 and 3/10; singlet ground states except the
x = 3/10 bc (+1,-1) triplet, Sz sectors weighted 1:2). Open symbols: many-body gap below 0.02t. The 4x4 x = 3/8 runs are omitted (two of
three twists usable).

  python python/make_fig_incoh.py   -> figures/fig_incoh.pdf (+ .png), figures/fig_incoh_data.txt
"""
import glob

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_compress_nb import merge_spin0, poles
from analyze_sigpole import sigma_poles
from make_figs import C, INK, INK2, save

W0, GMIN = 0.3, 0.02
R = 'results/'
SH = R + 'ed2d_spq/L1_4_1_L2_0_4_bcm1+1_tpm0.3_tAA1_tAB1_tBB1_U8'
SY = R + 'ed2d_sym/L1_4_2_L2_m1_4_bc{}_tpm0.3_tAA1_tAB1_tBB1_U8_{}.npz'
SY20 = R + 'ed2d_sym/L1_4_2_L2_m2_4_bc{}_tpm0.3_tAA1_tAB1_tBB1_U8_{}.npz'
T4 = R + 'ed2d_tw4x4/L1_4_0_L2_0_4_tw*_tpm0.3_tAA1_tAB1_tBB1_U8{}.npz'
SETS = {
    'sheared 16': [(0, [SH + '_n8.npz']), (1 / 16, [SH + '_n8_7.npz']), (1 / 8, [SH + '_n7.npz']),
                   (3 / 16, [SH + '_n7_6.npz']), (1 / 4, [SH + '_n6.npz']),
                   (3 / 8, [R + 'ed2d_scan/L1_4_1_L2_0_4_bc+1+1_tpm0.3_tAA1_tAB1_tBB1_U8_n5.npz'])],
    '4×4 twisted': [(0, [R + 'ed2d_scan/L1_4_0_L2_0_4_bc+1m1_tpm0.3_tAA1_tAB1_tBB1_U8_n8.npz'])]
                   + [(x, sorted(glob.glob(T4.format(tag))))
                      for x, tag in ((1 / 16, '_n8_7_s0'), (1 / 8, '_n7'), (3 / 16, '_n7_6_s0'), (1 / 4, '_n6'))],
    '18 sites': [(0, sorted(glob.glob(R + 'ed2d18/*tpm0.3*_n9.npz'))), (1 / 9, sorted(glob.glob(R + 'ed2d18/*tpm0.3*_n8.npz'))),
                 (2 / 9, [{SY.format('+1+1', 'n7'): 1, SY.format('+1+1', 'n8_6'): 2},
                          {SY.format('m1+1', 'n7'): 1, SY.format('m1+1', 'n8_6'): 2},
                          {SY.format('+1m1', 'n7'): 1}, {SY.format('m1m1', 'n7'): 1}]),
                 (1 / 3, [{SY.format('+1m1', 'n6'): 1, SY.format('+1m1', 'n7_5'): 2, SY.format('+1m1', 'n8_4'): 2},
                          {SY.format('m1m1', 'n6'): 1, SY.format('m1m1', 'n7_5'): 2, SY.format('m1m1', 'n8_4'): 2},
                          {SY.format('+1+1', 'n6'): 1}, {SY.format('m1+1', 'n6'): 1}])],
    '20 sites': [(1 / 5, [SY20.format(bc, 'n8') for bc in ('+1+1', '+1m1', 'm1m1')]),
                 (3 / 10, [SY20.format('+1+1', 'n7'), {SY20.format('+1m1', 'n7'): 1, SY20.format('+1m1', 'n8_6'): 2},
                           SY20.format('m1m1', 'n7')])],
}


def measures(P, W):
    s, Rj = sigma_poles(P, W)
    c = Rj / (s ** 2 + W0 ** 2)
    win = np.abs(s) < 1.5
    w15 = Rj[win].max() / Rj[win].sum() if win.any() and Rj[win].sum() > 0 else np.nan
    return w15, c.sum() ** 2 / (c ** 2).sum()


def run_measures(fn):
    r = merge_spin0(fn)
    out = [measures(*poles(r, ik, 'c')) for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))]
    return np.array(out), float(r['ritz_gap'])


def multiplet_measures(weights):
    """T -> 0 average over a degenerate spin multiplet: the electron spectra of its Sz-sector runs ({file: weight}, the Sz = m
    run standing for +-m), each sector's poles referenced to the common E0 and mu = (min E0_p - min E0_m)/2."""
    runs = [(dict(np.load(fn)), wt) for fn, wt in weights.items()]
    wsum = sum(wt for _, wt in runs)
    E0 = min(float(r['E0']) for r, _ in runs)
    assert max(float(r['E0']) for r, _ in runs) - E0 < 1e-8, 'multiplet sectors not degenerate'
    mu = (min(float(r['E0_p']) for r, _ in runs) - min(float(r['E0_m']) for r, _ in runs)) / 2
    out = []
    for ik in sorted(set(runs[0][0]['ks_m'].tolist()) & set(runs[0][0]['ks_p'].tolist())):
        P = np.concatenate([sg * (r[f'P_{sd}_{ik}_c_exp'] - E0) - mu for r, _ in runs for sd, sg in (('m', -1), ('p', 1))])
        W = np.concatenate([r[f'W_{sd}_{ik}_c_exp'] * wt / wsum for r, wt in runs for sd in ('m', 'p')])
        out.append(measures(P, W))
    return np.array(out), min(float(r['ritz_gap']) for r, _ in runs)


def main():
    data, lines = {}, [__doc__.strip().splitlines()[0], '', f'{"cluster":14s} {"x":>6s} {"nrun":>4s} {"nk":>4s} {"min gap":>8s} {"w15":>6s} {"PR":>6s}']
    for name, items in SETS.items():
        pts = []
        for x, files in items:
            M, gaps = [], []
            for fn in files:   # a file (ed2d.py run) or {file: weight} (ed2d_sym Sz sectors of one ground level)
                m, g = multiplet_measures(fn) if isinstance(fn, dict) else run_measures(fn)
                if name == "4×4 twisted" and len(files) > 3 and g < GMIN:   # many twists: drop nearly degenerate ones
                    continue
                M.append(m); gaps.append(g)
            M = np.vstack(M)
            w15, pr = np.nanmedian(M[:, 0]), np.median(M[:, 1])
            pts.append((x, w15, pr, min(gaps)))
            nmul = sum(isinstance(fn, dict) and len(fn) > 1 for fn in files)
            lines.append(f'{name:14s} {x:6.4f} {len(gaps):4d} {len(M):4d} {min(gaps):8.3f} {w15:6.2f} {pr:6.1f}'
                         + (f'   ({nmul} of them spin-multiplet averages)' if nmul > 1 else '   (1 of them a spin-multiplet average)' if nmul else ''))
        data[name] = np.array(pts)
    # all runs are U = 8t, t' = -0.3t: the color of that series in fig_closure; clusters by marker and line style
    style = {'sheared 16': (C[1], 'o', '-'), '4×4 twisted': (C[1], 's', '--'), '18 sites': (C[1], '^', ':'), '20 sites': (C[1], 'D', '-.')}
    label = {'sheared 16': 'sheared 16-site', '4×4 twisted': '4×4', '18 sites': '18-site', '20 sites': '20-site'}
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5), sharex=True)
    for name, A in data.items():
        col, mk, ls = style[name]
        for ax, j in zip(axs, (1, 2)):
            ax.plot(A[:, 0], A[:, j], color=col, lw=1.0, ls=ls, zorder=1)
            for x, y, g in zip(A[:, 0], A[:, j], A[:, 3]):
                op = g < GMIN
                ax.plot(x, y, mk, color=col, ms=5.5, mec=col if op else 'white', mew=0.9 if op else 0.6,
                        mfc='white' if op else col, zorder=2)
    for ax in axs:
        ax.axvspan(3 / 16, 1 / 4, color=INK2, alpha=0.10, lw=0, zorder=0)
        ax.set_xlabel('hole doping $x$')
        ax.set_xticks([0, 1 / 8, 1 / 4, 3 / 8], ['0', '1/8', '1/4', '3/8'])
    axs[0].set_ylabel(r'largest-pole share $w_{1.5}$')
    axs[0].set_ylim(0, 1.05)
    axs[1].set_ylabel(r'participation ratio $N_{\rm p}$')
    axs[1].set_ylim(0, None)
    axs[0].set_title('(a)', fontsize=9, loc='left', color=INK)
    axs[1].set_title('(b)', fontsize=9, loc='left', color=INK)
    axs[0].legend([plt.Line2D([], [], color=style[n][0], marker=style[n][1], ls=style[n][2], lw=1.0, ms=5.5, mec='white', mew=0.6)
                   for n in data], [label[n] for n in data], frameon=False, fontsize=7.5, loc='upper right', handlelength=2.2, ncol=2, columnspacing=1.0)
    axs[0].text(0.219, 0.62, 'pseudogap\nends (4×4)', ha='center', va='center', fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, 'fig_incoh')
    with open('figures/fig_incoh_data.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
