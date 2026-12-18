"""Pole content of the hidden-fermion self-energy Sigma_qt on the Fermi surface (twisted 4x4, U = 8t, t' = -0.3t).

Sigma_qt = b_1^2 G^(2) is the level-2 remainder of the exact continued fraction of the electron spectrum at each k (exact in the
Hubbard model, Eq. twocomp). Its poles s_j and residues R_j are the eigenvalues and first-component weights of the Jacobi matrix
of levels >= 2 (make_fig_coupling.level2). Fermi surface: |eps_k - mu0| < 0.5t, mu0 the U = 0 Fermi energy. Every twist in
results/ed2d_tw4x4 with many-body gap >= 0.02t; momenta with identical spectra (symmetry copies) are shown once.
Each row is one momentum, placed at its angle about Gamma (phi = arctan(min|k|/max|k|) with k folded into the first zone,
0 = antinode, 45 deg = node; momenta at the same angle are offset by 0.8 deg); each dot is one pole within 1.5t of mu, with
area proportional to R_j. Per momentum the data file lists w15 = largest residue / total residue among those poles (as in
fig_incoh) and the window weight; the summary lines give, over the distinct momenta off the antinode (phi >= 15 deg), the
median and range of w15, the share of the window weight within 0.3t of mu, and how many dominant poles lie within 0.3t.

Second figure: -Im Sigma_qt(k, w + i eta)/pi (all poles, Lorentzian eta = 0.05t) at one momentum per angle bin (antinode
< 15 deg, middle 15-30, node 30-45) and doping, the momentum whose w15 is closest to the bin median (except x = 1/8 antinode:
the momentum of Table dopk, see OVERRIDE); sticks mark the poles
within 1.5t, drawn to the peak height R_j/(pi eta) that each would have alone.

fig_sigq_curves_c adds -Im Sigma_c(k, w + i eta)/pi at the same momenta (same eta, same units of t), on a log scale, with the
Sigma_qt poles within 1.5t as a linear rug along the bottom (height proportional to R_j, one scale for all panels), and the
electron spectral function A_c(k, w) at the same momentum (same eta) shaded behind, on a linear right axis (one scale).

fig_sigq_spectra: A_c and A_q (q = c(2n - 1)) at the same momenta, A_q from A_c exactly (fig_spectra); green ticks mark the
Sigma_c poles with R >= 0.1t^2.

  python python/make_fig_sigq.py   -> figures/fig_sigq.pdf, fig_sigq_curves.pdf, fig_sigq_curves_c.pdf, fig_sigq_spectra.pdf (+ .png),
                                       figures/fig_sigq_data.txt
"""
import glob

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_cf import lanczos_measure
from analyze_compress_nb import merge_spin0, poles
from make_fig_coupling import level2, mu0
from make_figs import C, INK, INK2, save

GMIN, WIN, KFS, AN = 0.02, 1.5, 0.5, 15.0
T4 = 'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw*_tpm0.3_tAA1_tAB1_tBB1_U8{}.npz'
DOPS = [('1/16', '_n8_7_s0'), ('1/8', '_n7'), ('3/16', '_n7_6_s0'), ('1/4', '_n6')]
RSCALE = 9.0          # marker area (pt^2) per unit residue (t^2)
ETA = 0.05            # Lorentzian broadening (t) of the spectral curves
CMP = False           # also draw -Im Sigma_c (fig_sigq_curves_c)
AMAX = 6.0            # 1/t; right-axis range of A_c(k, w) in fig_sigq_curves_c
RUGMAX = 7.5          # t^2; in fig_sigq_curves_c the Sigma_qt poles are a linear rug, R = RUGMAX at 1/2 of the panel height
# x = 1/8 antinode: the momentum of Table dopk and Sec. pole, k = (0.08, 0.92)pi on the (1/3, 1/3) twist (the bin has two
# momenta, and the median rule would pick the other one, which has no Sigma_c pole near mu).
OVERRIDE = {('1/8', 'antinode'): (0.08, 0.92)}
# Bins with an even number of momenta can tie exactly (two w15 equidistant from the median); floating-point noise then decides,
# and it differs between numpy/LAPACK builds. These pins (twist, k/pi) keep the momenta of the published figure (2026-12-04).
PIN = {('1/16', 'antinode'): ('0.3333_0.3333', (1.08, 0.08)), ('1/16', 'middle'): ('1.0000_1.0000', (0.75, 0.25)),
       ('3/16', 'middle'): ('0.7750_0.4150', (0.19, 0.60))}
BINS = [('antinode', 0, 15), ('middle', 15, 30), ('node', 30, 45.01)]


def fs_rows(files):
    rows, seen, ntw = [], set(), 0
    for fn in files:
        r = merge_spin0(fn)
        if float(r['ritz_gap']) < GMIN:
            continue
        ntw += 1
        m0 = mu0(float(r['n']), -0.3)
        for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
            if abs(float(r['eps'][ik]) - m0) >= KFS:
                continue
            Pc, Wc = poles(r, ik, 'c')
            a, b = lanczos_measure(Pc, Wc)
            sa, Ra = level2(a, b)
            nc = min(len(a) - 1, len(b))
            sc, phi = np.linalg.eigh(np.diag(a[1:nc + 1]) + np.diag(b[1:nc], 1) + np.diag(b[1:nc], -1))
            Rc = b[0] ** 2 * phi[0] ** 2          # poles of Sigma_c (analyze_sigpole.sigma_poles)
            win = np.abs(sa) < WIN
            s, R = sa[win], Ra[win]
            key = tuple(np.round(sorted(zip(R, s), reverse=True)[:4], 2).ravel())
            if key in seen:
                continue
            seen.add(key)
            kf = np.abs(np.mod(r['ks'][ik] + np.pi, 2 * np.pi) - np.pi)
            rows.append(dict(ang=float(np.degrees(np.arctan2(kf.min(), kf.max()))), s=s, R=R, w15=R.max() / R.sum(),
                             s_all=sa, R_all=Ra, s_c=sc, R_c=Rc, Pc=Pc, Wc=Wc / Wc.sum(),
                             xi=float(r['eps'][ik]) - float(r['mu']), U=float(r['U']), k=r['ks'][ik] / np.pi, tw=fn.split('_tw')[-1][:13]))
    rows.sort(key=lambda d: (d['ang'], -d['w15']))
    return rows, ntw


def representative(rows, lo, hi, x=None, lab=None):
    """The momentum in the angle bin whose w15 is closest to the bin median (None if the bin is empty), unless OVERRIDE
    names a momentum for (x, bin)."""
    sel = [d for d in rows if lo <= d['ang'] < hi]
    if not sel:
        return None
    if (x, lab) in PIN:
        tw, kt = PIN[(x, lab)]
        hit = [d for d in sel if d['tw'] == tw and np.allclose(np.mod(np.round(d['k'], 2), 2), kt)]
        if hit:
            return hit[0]
    if (x, lab) in OVERRIDE:
        kt = np.array(OVERRIDE[(x, lab)])
        fold = lambda k: np.sort(np.abs(np.mod(np.asarray(k) + 1, 2) - 1))
        return min(sel, key=lambda d: np.abs(fold(d['k']) - np.sort(kt)).sum())
    med = np.median([d['w15'] for d in sel])
    return min(sel, key=lambda d: (round(abs(d['w15'] - med), 9), d['tw'], tuple(np.round(d['k'], 2))))


def fig_curves(data):
    """-Im Sigma_qt(k, w + i eta)/pi at one representative momentum per angle bin and doping, with the poles as sticks."""
    w = np.linspace(-WIN, WIN, 1201)
    fig, axs = plt.subplots(len(BINS), len(data), figsize=(7.0, 4.6), sharex=True, sharey='row')
    lines = []
    for j, (x, rows, _) in enumerate(data):
        for i, (lab, lo, hi) in enumerate(BINS):
            ax = axs[i, j]
            d = representative(rows, lo, hi, x, lab)
            ax.axvline(0, ymax=0.74 if CMP else 1, color=INK2, lw=0.7, zorder=1)   # stops below the k label
            ax.grid(False)
            if d is None:
                ax.text(0.5, 0.5, 'no momentum', transform=ax.transAxes, ha='center', va='center', fontsize=7, color=INK2)
                continue
            lor = lambda ss, RR: (RR[:, None] * (ETA / np.pi) / ((w[None, :] - ss[:, None]) ** 2 + ETA ** 2)).sum(0)
            A = lor(d['s_all'], d['R_all'])
            if CMP:
                ax.plot(w, lor(d['s_c'], d['R_c']), color=C[2], lw=1.1, zorder=4)
                axR = ax.twinx()                 # A_c(k, w), linear, behind the self-energies; one scale for all panels
                axR.fill_between(w, lor(d['Pc'], d['Wc']), color=INK2, alpha=0.18, lw=0)
                axR.plot(w, lor(d['Pc'], d['Wc']), color=INK2, lw=0.7)
                axR.set_ylim(0, AMAX)
                axR.grid(False)
                if j < len(data) - 1:
                    axR.set_yticks([])
                    axR.spines['right'].set_visible(False)
                else:
                    axR.spines['right'].set_visible(True)
                if j == len(data) - 1 and i == 1:
                    axR.set_ylabel(r'$A_c(\mathbf{k},\omega)$ ($1/t$)', fontsize=8, color=INK2)
                rug = ax.twinx()                 # Sigma_qt poles as a linear rug in the bottom quarter of the panel
                rug.vlines(d['s'], 0, d['R'], color=C[1], lw=0.9, alpha=0.7, zorder=2)
                rug.set_ylim(0, 2 * RUGMAX)
                rug.set_yticks([])
                rug.grid(False)
                rug.spines['right'].set_visible(False)
                axR.set_zorder(0)                # stacking: A_c shading, then the pole rug, then the curves
                rug.set_zorder(1)
                ax.set_zorder(2)
                ax.patch.set_visible(False)
            if not CMP:
                ax.vlines(d['s'], 0, d['R'] / (np.pi * ETA), color=C[1], lw=0.9, alpha=0.8, zorder=2)
            ax.plot(w, A, color=C[0], lw=1.1, zorder=3)
            kf = -(np.mod(-np.asarray(d['k'], dtype=float) + 1, 2) - 1)     # k/pi folded into (-1, 1]
            kf = np.where(np.abs(kf) < 0.005, 0.0, kf)                        # no "-0.00"
            kl = '\\mathbf{k}=' if (i, j) == (0, 0) else ''                       # "k =" on the first panel only
            ax.text(0.97, 0.97, f'${kl}({kf[0]:.2f},{kf[1]:.2f})\\pi$\n$w_{{1.5}}={d["w15"]:.2f}$',
                    transform=ax.transAxes, ha='right', va='top', fontsize=6.5, color=INK2)
            lines.append(f'{x:>5s} {lab:8s} twist {d["tw"]} k/pi=({d["k"][0]:+.2f},{d["k"][1]:+.2f}) '
                         f'folded ({kf[0]:+.2f},{kf[1]:+.2f}) angle {d["ang"]:.1f} w15 {d["w15"]:.2f}')
        axs[0, j].set_title(f'$x={x}$', fontsize=9, color=INK)
        axs[-1, j].set_xlabel(r'$\omega-\mu$ ($t$)')
        axs[-1, j].set_xticks([-1, 0, 1])
    for i, (lab, lo, hi) in enumerate(BINS):
        axs[i, 0].set_ylabel(f'{lab}\n' + (r'$-\mathrm{Im}\,\Sigma/\pi$ ($t$)' if CMP else
                                            r'$-\mathrm{Im}\,\Sigma_{\tilde q}/\pi$ ($t$)'), fontsize=8)
        if CMP:
            axs[i, 0].set_yscale('log')
            axs[i, 0].set_ylim(1e-3, 1e4)                # headroom for the k label
        else:
            axs[i, 0].set_ylim(0, None)
    axs[1, 0].plot([], [], color=C[0], lw=1.1, label=(r'$-\mathrm{Im}\,\Sigma_{\tilde q}/\pi$' if CMP else f'$\\eta={ETA}t$'))
    if not CMP:
        axs[1, 0].vlines([], 0, 1, color=C[1], lw=0.9, label=r'poles, $R_j/\pi\eta$')
    else:
        axs[1, 0].plot([], [], color=C[2], lw=1.1, label=r'$-\mathrm{Im}\,\Sigma_c/\pi$')
        axs[1, 0].vlines([], 0, 1, color=C[1], lw=0.9, alpha=0.7, label=r'$\Sigma_{\tilde q}$ poles ($\propto R_j$)')
        axs[1, 0].fill_between([], [], color=INK2, alpha=0.18, lw=0, label=r'$A_c$ (right axis)')
    axs[1, 0].legend(fontsize=6, loc='upper left' if CMP else 'center right', handlelength=1.2, borderaxespad=0.2,
                     labelspacing=0.25)
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    save(fig, 'fig_sigq_curves_c' if CMP else 'fig_sigq_curves')
    return lines


def fig_spectra(data):
    """A_c and A_q (q = 2d - c = c(2n - 1)) at the momenta of fig_curves. A_q from A_c pole by pole, exactly in the Hubbard model:
    [c_k, H] = xi_k c_k + U d_k gives <q> = [2(w - xi_k)/U - 1] <c> for every pole w (checked against stored q spectra to 1e-11)."""
    w = np.linspace(-WIN, WIN, 1201)
    fig, axs = plt.subplots(len(BINS), len(data), figsize=(7.0, 4.6), sharex=True, sharey=True)
    lor = lambda P, W: (W[:, None] * (ETA / np.pi) / ((w[None, :] - P[:, None]) ** 2 + ETA ** 2)).sum(0)
    for j, (x, rows, _) in enumerate(data):
        for i, (lab, lo, hi) in enumerate(BINS):
            ax = axs[i, j]
            d = representative(rows, lo, hi, x, lab)
            ax.axvline(0, color=INK2, lw=0.7, zorder=1)
            ax.grid(False)
            if d is None:
                continue
            Wq = d['Wc'] * (2 * (d['Pc'] - d['xi']) / d['U'] - 1) ** 2
            ax.plot(w, lor(d['Pc'], d['Wc']), color=INK, lw=1.1, zorder=3)
            ax.plot(w, lor(d['Pc'], Wq), color=C[3], lw=1.1, zorder=4)
            strong = (np.abs(d['s_c']) < WIN) & (d['R_c'] >= 0.1)
            for sc in d['s_c'][strong]:
                ax.plot([sc, sc], [60, 300], color=C[2], lw=1.4, zorder=5, solid_capstyle='butt')
            ax.text(0.03, 0.97, f'$\\theta={d["ang"]:.0f}^\\circ$', transform=ax.transAxes, ha='left', va='top', fontsize=6.5,
                    color=INK2)
        axs[0, j].set_title(f'$x={x}$', fontsize=9, color=INK)
        axs[-1, j].set_xlabel(r'$\omega-\mu$ ($t$)')
        axs[-1, j].set_xticks([-1, 0, 1])
    for i, (lab, lo, hi) in enumerate(BINS):
        axs[i, 0].set_ylabel(f'{lab}\n' + r"$A(k,\omega)$ ($1/t$)", fontsize=8)
    axs[0, 0].set_yscale('log')
    axs[0, 0].set_ylim(1e-4, 300)
    axs[1, 0].plot([], [], color=INK, lw=1.1, label=r'$A_c$')
    axs[1, 0].plot([], [], color=C[3], lw=1.1, label=r'$A_q$')
    axs[1, 0].plot([], [], color=C[2], lw=1.4, label=r'$\Sigma_c$ poles ($R\geq0.1t^2$)')
    axs[1, 0].legend(fontsize=6.5, loc='lower left', handlelength=1.2)
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    save(fig, 'fig_sigq_spectra')


def main():
    data = [(x, *fs_rows(sorted(glob.glob(T4.format(tag))))) for x, tag in DOPS]
    lines = [__doc__.strip().splitlines()[0], '',
             f'{"x":>5s} {"twist":13s} {"k/pi":>14s} {"angle":>6s} {"w15":>5s} {"npole":>5s} {"W_win":>6s}  largest poles (R@s)']
    fig, axs = plt.subplots(1, len(data), figsize=(7.0, 3.0), sharex=True)
    for ax, (x, rows, ntw) in zip(axs, data):
        cnt = {}
        for d in rows:
            a0 = round(d['ang'], 1)
            y = d['ang'] + 0.8 * cnt.get(a0, 0)
            cnt[a0] = cnt.get(a0, 0) + 1
            ax.scatter(d['s'], np.full(len(d['s']), y), s=RSCALE * d['R'], color=C[0], alpha=0.75, lw=0, zorder=2)
            top = sorted(zip(d['R'], d['s']), reverse=True)[:4]
            lines.append(f'{x:>5s} {d["tw"]:13s} ({d["k"][0]:+.2f},{d["k"][1]:+.2f}) {d["ang"]:6.1f} {d["w15"]:5.2f} '
                         f'{len(d["s"]):5d} {d["R"].sum():6.2f}  ' + ' '.join(f'{rr:.2f}@{ss:+.2f}' for rr, ss in top))
        nan = sum(d['ang'] < AN for d in rows)
        offr = [d for d in rows if d['ang'] >= AN]
        off = [d['w15'] for d in offr]
        f03 = [d['R'][np.abs(d['s']) < 0.3].sum() / d['R'].sum() for d in offr]
        n03 = sum(abs(d['s'][np.argmax(d['R'])]) < 0.3 for d in offr)
        ax.axhline(AN, color=INK2, lw=0.7, ls='--', zorder=1)
        ax.axvline(0, color=INK2, lw=0.7, zorder=1)
        ax.set_ylim(-2, 48)
        ax.set_yticks([0, 15, 30, 45])
        ax.grid(False)
        ax.set_xlim(-WIN, WIN)
        ax.set_xticks([-1, 0, 1])
        ax.set_xlabel(r'$s_j-\mu$ ($t$)')
        ax.set_title(f'$x={x}$', fontsize=9, color=INK)
        lines.append(f'{x:>5s} twists {ntw}, distinct FS momenta {len(rows)} (antinodal {nan}); off-antinode median w15 '
                     f'{np.median(off):.2f}, range {min(off):.2f}-{max(off):.2f}; window weight within 0.3t of mu: median '
                     f'{np.median(f03):.2f}, max {max(f03):.2f}; dominant pole within 0.3t at {n03} of {len(offr)}')
    axs[0].set_ylabel(r'Fermi-surface angle $\theta$ (deg)')
    for ax in axs[1:]:
        ax.set_yticklabels([])
    for R in (1, 4):
        axs[-1].scatter([], [], s=RSCALE * R, color=C[0], alpha=0.75, lw=0, label=f'$R_j={R}t^2$')
    axs[-1].legend(fontsize=7, loc='lower right', handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(w_pad=0.6)
    save(fig, 'fig_sigq')
    lines += ['', 'Representative momenta of fig_sigq_curves (w15 closest to the median of the angle bin):'] + fig_curves(data)
    global CMP
    CMP = True
    fig_curves(data)
    CMP = False
    fig_spectra(data)
    with open('figures/fig_sigq_data.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(l for l in lines if 'twists' in l or 'twist ' in l))


if __name__ == '__main__':
    main()
