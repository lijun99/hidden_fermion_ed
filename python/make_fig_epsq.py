"""Dispersion of the hidden-fermion level eps_qtilde(k) = a_1(k) against the electron dispersion eps_k.

a_1(k) is the first continued-fraction coefficient beyond the electron (Sec. II): the static level of qtilde and the
residue-weighted centroid of the poles of Sigma_c(k). Open markers: the dominant low-energy pole s_1 of Sigma_c
(analyze_sigpole, w0 = 0.3t), shown where it carries f_1 >= 0.5 of the low-energy slope.
Also prints, per run, the fit a_1(k) = A + sum_d c_d cos(k.d) over NN and NNN bonds (rms) and the isotropic slope B
of a_1 = A + B g1(k), g1 = -2(cos kx + cos ky).

  python python/make_fig_epsq.py   -> figures/fig_epsq.pdf (+ .png), figures/fig_epsq_data.txt
"""
import glob

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_cf import lanczos_measure
from analyze_compress_nb import merge_spin0, poles
from analyze_sigpole import kmeasures
from make_figs import C, INK, INK2, save

BONDS = [(1, 0), (0, 1), (1, 1), (1, -1)]


def run_points(fn, w0=0.3, delta=0.15):
    r = merge_spin0(fn)
    iks = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
    rows = []
    for ik in iks:
        P, W = poles(r, ik, 'c')
        a, _ = lanczos_measure(P, W)
        m = kmeasures(P, W, w0, delta)
        rows.append((*r['ks'][ik], float(r['eps'][ik]), a[1], m['s1'], m['f1']))
    return r, np.array(rows)


def fits(A):
    K = A[:, :2]
    X = np.column_stack([np.ones(len(K))] + [np.cos(K @ np.array(d, float)) for d in BONDS])
    c, *_ = np.linalg.lstsq(X, A[:, 3], rcond=None)
    rms = np.sqrt(np.mean((X @ c - A[:, 3]) ** 2))
    g1 = -2 * (np.cos(K[:, 0]) + np.cos(K[:, 1]))
    g2 = -4 * np.cos(K[:, 0]) * np.cos(K[:, 1])
    Xi = np.column_stack([np.ones(len(K)), g1, g2])
    ci, *_ = np.linalg.lstsq(Xi, A[:, 3], rcond=None)
    return c, rms, ci


def main():
    R = 'results/'
    panels = [
        ('(a)  x = 0', [(R + 'ed2d_allk/L1_4_0_L2_0_4_bc+1+1_tAA1_tAB1_tBB1_U8_n8.npz', '4×4'),
                   (R + 'ed2d18/L1_4_2_L2_m1_4_bc+1m1_tAA1_tAB1_tBB1_U8_n9.npz', '18-site'),
                   (R + 'ed2d18/L1_4_2_L2_m1_4_bcm1+1_tAA1_tAB1_tBB1_U8_n9.npz', '18-site')]),
        ('(b)  x = 1/8 (4×4), 1/9 (18-site)', [(R + 'ed2d_allk/L1_4_0_L2_0_4_bc+1+1_tAA1_tAB1_tBB1_U8_n7.npz', '4×4')]
         + [(f, '18-site') for f in sorted(glob.glob(R + 'ed2d18/L1_4_2_L2_m1_4_bc*_tAA1_tAB1_tBB1_U8_n8.npz')) if 'tpm' not in f]),
    ]
    style = {'4×4': (C[0], 'o'), '18-site': (C[1], 's')}
    lines = ['# fig_epsq: per run, a_1(k) bond fit A, c_(1,0), c_(0,1), c_(1,1), c_(1,-1), rms; isotropic A, B (g1), C (g2)']
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.5), sharex=True, sharey=True)
    e = np.linspace(-4.2, 4.2, 2)
    for i, (ax, (title, runs)) in enumerate(zip(axs, panels)):
        ax.plot(e, -e, color=INK2, lw=0.8, ls='--', zorder=1,
                label=r'$-\varepsilon_{\mathbf{k}}=\varepsilon_{\mathbf{k}+\mathbf{Q}}$' if i else None)
        ax.axhline(0, color=INK2, lw=0.6, zorder=1)
        done = set()
        afold = []
        for fn, lab in runs:
            r, A = run_points(fn)
            c, rms, ci = fits(A)
            afold.append(float(r['U']) * float(r['n']) / 2 - float(r['mu']))    # static fold: eps_{k+Q} + U n_s - mu
            lines.append(f'{fn.split("/")[-1]:58s} x={1 - float(r["n"]):.3f} bond fit ' + ' '.join(f'{v:6.3f}' for v in c)
                         + f' rms={rms:.1e} | iso A={ci[0]:.3f} B={ci[1]:.3f} C={ci[2]:.3f} | U n_s - mu={afold[-1]:.3f}')
            col, mk = style[lab]
            z = 5 if lab == '4×4' else 3
            first = lab not in done
            done.add(lab)
            ax.plot(A[:, 2], A[:, 3], mk, color=col, ms=5.5 if z == 5 else 5, mec='white', mew=0.6, ls='none', zorder=z,
                    label=rf'$\varepsilon_{{\tilde q}}(\mathbf{{k}})$, {lab}' if first else None)
            sel = A[:, 5] >= 0.5
            ax.plot(A[sel, 2], A[sel, 4], mk, color=col, ms=7 if z == 5 else 6, mfc='none', mew=1.0, ls='none', zorder=z - 1,
                    label=rf'pole of $\Sigma_c$, {lab}' if first else None)
        if i:   # doped: the static fold carries the Hartree shift U n_s - mu (mean over the runs of the panel)
            af = float(np.mean(afold))
            ax.plot(e, -e + af, color=INK2, lw=0.9, ls='-.', zorder=1,
                    label=r'$\tilde\varepsilon_{\mathbf{k}+\mathbf{Q}}-\mu$ (doped)')
            lines.append(f'# panel (b) fold offset U n_s - mu: mean {af:.3f}, range {min(afold):.3f}..{max(afold):.3f}')
        ax.set_title(title, fontsize=9, loc='left', color=INK)
        ax.set_ylabel(r'$(\omega-\mu)/t$')
    axs[1].set_xlabel(r'$\varepsilon_{\mathbf{k}}/t$')
    axs[0].set_ylim(-6, 7.5)
    h, l = axs[1].get_legend_handles_labels()
    axs[1].legend(h, l, loc='lower left', fontsize=6.5, handletextpad=0.3, borderaxespad=0.3)
    axs[1].text(0.98, 0.02, 'U = 8t, t′ = 0', transform=axs[1].transAxes, ha='right', va='bottom', fontsize=7, color=INK2)
    fig.tight_layout(h_pad=0.6)
    save(fig, 'fig_epsq')
    with open('figures/fig_epsq_data.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
