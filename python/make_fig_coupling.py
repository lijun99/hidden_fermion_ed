"""Coupling of the electron to the second link, and coherence of Sigma_qt on the Fermi surface (twisted 4x4, U = 8t, t' = -0.3t).

Per k, from the continued fraction of the exact electron spectrum (energies from mu): a_1 = eps_qt(k) - mu and the level-2
self-energy Sigma_qt = b_1^2 G^(2) (poles s_j, residues R_j). Fermi surface: |eps_k - mu0| < 0.5t, mu0 the U = 0 Fermi energy
of the infinite lattice at the same filling; angle about Gamma (0 = antinode, 45 deg = node).
  R  = V^2 / a_1^2 on the Fermi surface (bare coupling, equal-time), V^2 = U^2 m (1 - m), m = n/2, with a_1 corrected to
       eps_k = mu0 by its linear dependence on eps_k - mu0 (fitted over |eps_k - mu0| < t, all twists of a doping pooled).
  R* = V^2 / |i w0 - a_1 - Sigma_qt(i w0)|^2, w0 = 0.3t (dressed coupling: Im Sigma_c = R* Im Sigma_qt exactly on the real
       axis, with i w0 -> omega + i0).
  w15 = largest residue / total residue of Sigma_qt within 1.5t of mu (1 = one coherent pole).
Twists: every run in results/ed2d_tw4x4 with many-body gap >= 0.02t (3 at x = 1/16, 9 at 1/8, 8 at 3/16 and 1/4, 2 at 3/8).
Odd electron numbers: the two spin sectors averaged (merge_spin0).

  python python/make_fig_coupling.py   -> figures/fig_coupling.pdf (+ .png), figures/fig_coupling_data.txt
"""
import glob

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_cf import lanczos_measure
from analyze_compress_nb import merge_spin0, poles
from make_figs import C, INK, INK2, save

GMIN, WIN, FSW, W0 = 0.02, 1.5, 0.5, 0.3
T4 = 'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw*_tpm0.3_tAA1_tAB1_tBB1_U8{}.npz'
DOPS = [(1 / 16, '_n8_7_s0'), (1 / 8, '_n7'), (3 / 16, '_n7_6_s0'), (1 / 4, '_n6'), (3 / 8, '_n5')]
BINS = [('antinode, $<15^\\circ$', 0, 15), ('$15$–$30^\\circ$', 15, 30), ('node, $30$–$45^\\circ$', 30, 45.01)]


def mu0(n, tp, L=600):
    k = np.linspace(-np.pi, np.pi, L, endpoint=False)
    kx, ky = np.meshgrid(k, k)
    e = np.sort((-2 * (np.cos(kx) + np.cos(ky)) - 4 * tp * np.cos(kx) * np.cos(ky)).ravel())
    return e[int(round(n / 2 * e.size)) - 1]


def level2(a, b):
    """Poles and residues of Sigma^(2) = b_1^2 G^(2) from the Jacobi matrix of levels >= 2."""
    m = min(len(a) - 2, len(b) - 1)
    T = np.diag(a[2:2 + m]) + np.diag(b[2:1 + m], 1) + np.diag(b[2:1 + m], -1)
    s, phi = np.linalg.eigh(T)
    return s, b[1] ** 2 * phi[0] ** 2


def rows_for(files):
    rows, V2, used = [], None, 0
    for fn in files:
        r = merge_spin0(fn)
        if float(r['ritz_gap']) < GMIN:
            continue
        used += 1
        n, U = float(r['n']), float(r['U'])
        V2 = U ** 2 * (n / 2) * (1 - n / 2)
        m0 = mu0(n, -0.3)
        for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
            a, b = lanczos_measure(*poles(r, ik, 'c'))
            s, R = level2(np.asarray(a), np.asarray(b))
            win = np.abs(s) < WIN
            kf = np.abs(np.mod(r['ks'][ik] + np.pi, 2 * np.pi) - np.pi)
            D = 1j * W0 - a[1] - (R / (1j * W0 - s)).sum()
            rows.append(dict(a1=a[1], d=float(r['eps'][ik]) - m0, ang=np.degrees(np.arctan2(min(kf), max(kf))),
                             w15=R[win].max() / R[win].sum() if win.any() else np.nan, Rd=V2 / abs(D) ** 2))
    return rows, V2, used


def main():
    lines = [__doc__.strip().splitlines()[0], '',
             f'{"x":>6s} {"tw":>3s} {"V2":>6s} {"B":>6s} | R antinode / 15-30 / node (median [IQR] n) | '
             'R* same bins | w15 FS off-AN (median [IQR] n) | w15 FS antinode']
    Rpts, Dpts, Wpts = {b[0]: [] for b in BINS}, {b[0]: [] for b in BINS}, {'off': [], 'an': []}
    q = lambda v: np.nanpercentile(v, [25, 50, 75])
    for x, tag in DOPS:
        rows, V2, used = rows_for(sorted(glob.glob(T4.format(tag))))
        g = lambda key, sel: np.array([r_[key] for r_ in sel])
        near = [r_ for r_ in rows if abs(r_['d']) < 1.0]
        B = np.polyfit(g('d', near), g('a1', near), 1)[0]
        fs = [r_ for r_ in rows if abs(r_['d']) < FSW]
        txt = f'{x:6.4f} {used:3d} {V2:6.2f} {B:+6.2f} |'
        for name, lo, hi in BINS:
            sel = [r_ for r_ in fs if lo <= r_['ang'] < hi]
            if sel:
                q1, md, q3 = q(V2 / (g('a1', sel) - B * g('d', sel)) ** 2)
                Rpts[name].append((x, md, q1, q3))
                txt += f' {md:.2f} [{q1:.2f},{q3:.2f}] ({len(sel)})'
            else:
                txt += '   --  '
        txt += ' |'
        for name, lo, hi in BINS:
            sel = [q_ for q_ in fs if lo <= q_['ang'] < hi]
            if sel:
                q1, md, q3 = q(g('Rd', sel))
                Dpts[name].append((x, md, q1, q3))
                txt += f' {md:.2f} [{q1:.2f},{q3:.2f}]'
        txt += ' |'
        for key, sel in (('off', [r_ for r_ in fs if r_['ang'] >= 15]), ('an', [r_ for r_ in fs if r_['ang'] < 15])):
            w = g('w15', sel)
            q1, med, q3 = np.nanpercentile(w, [25, 50, 75])
            Wpts[key].append((x, med, q1, q3, len(sel)))
            txt += f' {med:.2f} [{q1:.2f}, {q3:.2f}] ({len(sel)}) |'
        lines.append(txt)

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), sharex=True)
    mk = ['o', 's', '^']

    def band(ax, A, j, dx, name, col=None, m=None):
        A = np.array(A)
        col, m = col or C[j], m or mk[j]
        ax.plot(A[:, 0] + dx, A[:, 1], color=col, lw=1.0, zorder=1)
        ax.errorbar(A[:, 0] + dx, A[:, 1], yerr=[A[:, 1] - A[:, 2], A[:, 3] - A[:, 1]], fmt=m, color=col, ms=4.5,
                    mec='white', mew=0.6, elinewidth=0.8, capsize=0, zorder=2, label=name)

    for j, (name, _, _) in enumerate(BINS):
        band(axs[0], Rpts[name], j, (j - 1) * 0.006, name)
        band(axs[1], Dpts[name], j, (j - 1) * 0.006, name)
    axs[0].set_ylabel(r'bare $R=V^2/(\varepsilon_{\tilde q}-\mu)^2$')
    axs[0].set_ylim(0, None)
    axs[1].set_ylabel(r'dressed $R^*$')
    axs[1].set_yscale('log')
    axs[1].set_ylim(0.02, 5)
    for j, (key, name, col, m) in enumerate((('off', r'away from antinode', C[3], 'D'), ('an', r'antinode', C[0], 'o'))):
        band(axs[2], Wpts[key], j, (j - 0.5) * 0.008, name, col, m)
    axs[2].set_ylabel(r'largest-pole share of $\Sigma_{\tilde q}$')
    axs[2].set_ylim(0, 1.05)
    for ax, lab in zip(axs, '(a) (b) (c)'.split()):
        ax.axvspan(3 / 16, 1 / 4, color=INK2, alpha=0.10, lw=0, zorder=0)
        ax.set_xlabel('hole doping $x$')
        ax.set_xticks([1 / 16, 1 / 8, 3 / 16, 1 / 4, 3 / 8], ['1/16', '1/8', '3/16', '1/4', '3/8'], fontsize=7.5)
        ax.set_title(lab, fontsize=9, loc='left', color=INK)
    axs[0].legend(frameon=False, fontsize=6.5, loc='upper right')
    axs[2].legend(frameon=False, fontsize=6.5, loc='upper left')
    fig.tight_layout()
    save(fig, 'fig_coupling')
    with open('figures/fig_coupling_data.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
