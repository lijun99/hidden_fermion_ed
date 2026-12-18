"""Paper figures (pitch A): exact vs {e,d}-projected self-energy, closure vs doping, Fermi-level frame angle rho_F.

  python python/make_figs.py      -> figures/fig_sigma.pdf, fig_closure.pdf, fig_rho.pdf (+ .png)
Palette: categorical slots 1-4 (validated; slots 3-4 below 3:1 on white, so every series also has its own marker + legend).
"""
import glob
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_cf import lanczos_measure
from analyze_closure import frame, measures, sigma_c, sigma_n
from analyze_compress_nb import GkN, merge_spin0, poles
import analyze_rhoF

C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
INK, INK2, GRID = '#1f1f1e', '#5f5e58', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 1.6})
os.makedirs('figures', exist_ok=True)


def save(fig, name):
    fig.savefig(f'figures/{name}.pdf', bbox_inches='tight')
    fig.savefig(f'figures/{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def k_index(r, target):
    ks = np.mod(r['ks'] / np.pi + 1, 2) - 1
    d = [min(np.hypot(*(np.abs(k) - np.abs(target))), np.hypot(*(np.abs(k[::-1]) - np.abs(target)))) for k in ks]
    return int(np.argmin(d))


def fig_sigma(eta=0.05):
    """Self-energies of the electron and of the gate q~, and the electron spectral function, 18 sites, k = (pi, 0).

    Sigma_qt(z) = z - a_1 - b_0^2 / Sigma_c(z) is the remainder of the electron's continued fraction (Eq. twocomp, exact in the
    Hubbard model), evaluated at z = w + i eta like Sigma_c, so both carry the same Lorentzian broadening. Colors as fig_sigq_curves_c.
    """
    cases = [('results/ed2d18/L1_4_2_L2_m1_4_bc+1m1_tAA1_tAB1_tBB1_U8_n9.npz', 'x = 0 (half filling)'),
             ('results/ed2d18/L1_4_2_L2_m1_4_bc+1m1_tAA1_tAB1_tBB1_U8_n8.npz', 'x = 1/9')]
    w = np.linspace(-4, 4, 1601)
    z = w + 1j * eta
    AMAX = 3.0                                                  # right-axis range of A_c (1/t), common to both panels
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True)
    for j, (fn, title) in enumerate(cases):
        r = dict(np.load(fn))
        ik = k_index(r, (1.0, 0.0))
        P, W = poles(r, ik, 'c')
        W = W / W.sum()
        a, b = lanczos_measure(P, W)
        Sc = sigma_c(P, W, z)                                   # z - a_0 - 1/G_c
        Sq = z - a[1] - b[0] ** 2 / Sc
        Ac = -(W[None, :] / (z[:, None] - P[None, :])).sum(1).imag / np.pi
        ax = axs[j]
        axR = ax.twinx()                                        # A_c, linear, behind the self-energies
        axR.fill_between(w, Ac, color=INK2, alpha=0.18, lw=0)
        axR.plot(w, Ac, color=INK2, lw=0.8)
        axR.set_ylim(0, AMAX)
        axR.grid(False)
        axR.spines['right'].set_visible(True)
        if j == len(cases) - 1:
            axR.set_ylabel(r'$A_c(\mathbf{k},\omega)$ ($1/t$)', color=INK2)
        ax.set_zorder(axR.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.axvline(0, color=INK2, lw=0.7, zorder=1)
        ax.grid(False)
        ax.plot(w, -Sq.imag / np.pi, color=C[0], lw=1.2, zorder=3, label=r'$-\mathrm{Im}\,\Sigma_{\tilde q}/\pi$')
        ax.plot(w, -Sc.imag / np.pi, color=C[2], lw=1.2, zorder=4, label=r'$-\mathrm{Im}\,\Sigma_c/\pi$')
        ax.set_yscale('log')
        ax.set_ylim(1e-3, 3e2)
        ax.set_title(f'{title},  k = (π, 0)', fontsize=9, color=INK, loc='left')
        ax.set_xlabel(r'$\omega - \mu$  ($t$)')
    axs[0].set_ylabel(r'$-\mathrm{Im}\,\Sigma(\omega + i\eta)/\pi$ ($t$)')
    axs[0].fill_between([], [], color=INK2, alpha=0.18, lw=0, label=r'$A_c$ (right axis)')
    axs[0].legend(loc='upper left', fontsize=8)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'fig_sigma')


def _runid(fn):
    import re
    b = os.path.basename(fn).replace('.npz', '').replace('_tAA1_tAB1_tBB1', '')
    return re.sub(r'_s0$', '', b)


def closure_points(files, basis=('e', 'd'), w0=0.3, lam=0.5):
    """Per run: median and quartiles over k of lam_r/lam_c, and sum_k W(lam) of the electron and of the residual (wsum only when
    every momentum of the cluster is stored; runs with only the irreducible momenta get None)."""
    pts = []
    for fn in files:
        r = merge_spin0(fn)
        if r is None or not all(any(f'P_m_0_{x}_{t}' in r for t in ('cos', 'exp')) for x in basis):
            continue
        both = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
        ms = [measures(r, ik, basis, w0, [lam]) for ik in both]
        ratio = [m['lam_n'] / m['lam_c'] for m in ms]
        full = len(both) == len(r['ks'])
        pts.append(dict(run=_runid(fn), x=1 - float(r['n']), U=float(r['U']), tp=float(r.get('tp', 0.0)), N=len(r['ks']), med=float(np.median(ratio)),
                        q1=float(np.percentile(ratio, 25)), q3=float(np.percentile(ratio, 75)),
                        Wc=sum(m[f'Wc{lam:g}'] for m in ms) if full else None,
                        Wr=sum(m[f'Wn{lam:g}'] for m in ms) if full else None))
    return pts


SERIES = [((8, 0.0), 'U = 8t, t′ = 0', C[0], 'o'), ((8, -0.3), 'U = 8t, t′ = −0.3t', C[1], 's'),
          ((12, 0.0), 'U = 12t, t′ = 0', C[2], '^'), ((4, 0.0), 'U = 4t, t′ = 0', C[3], 'D')]


def _style(p):
    for (U, tp), lab, col, mk in SERIES:
        if p['U'] == U and abs(p['tp'] - tp) < 1e-9:
            return col, mk
    return None


def _offsets(pts, step=0.0024):
    """Spread the runs of one doping evenly about x, ordered by series, so that a run sits at the same x in both panels."""
    order = {s[0]: i for i, s in enumerate(SERIES)}
    xs = {}
    for x0 in sorted({round(p['x'], 4) for p in pts}):
        grp = sorted([p for p in pts if round(p['x'], 4) == x0], key=lambda p: (order[(p['U'], p['tp'])], p['N'], p['run']))
        for i, p in enumerate(grp):
            xs[p['run']] = p['x'] + (i - (len(grp) - 1) / 2) * step
    return xs


def fig_closure():
    """(a) median over k of lam_r/lam_c for {e,d} (filled) and {e,d,xo,xs,sf} (rings around the same run);
    (b) per run, sum_k W(0.5t) of the {e,d} residual over that of the electron, U >= 8t."""
    files = sorted(glob.glob('results/ed2d_scan/*.npz')) + sorted(glob.glob('results/ed2d18/*.npz')) \
        + sorted(glob.glob('results/ed2d_sf/*.npz'))
    pts = [p for p in closure_points(files) if _style(p) and p['x'] < 0.39]
    ext = closure_points(sorted(glob.glob('results/ed2d_nbscan/*.npz')) + sorted(glob.glob('results/ed2d_sf/*.npz')),
                         basis=('e', 'd', 'xo', 'xs', 'sf'))
    xs = _offsets(pts)
    missing = [e['run'] for e in ext if e['run'] not in xs]
    assert not missing, missing
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 5.2), sharex=True)
    ax = axs[0]
    seen = set()
    for p in pts:
        col, mk = _style(p)
        lab = next(l for (k, l, c, m) in SERIES if k == (p['U'], p['tp']))
        ax.errorbar(xs[p['run']], p['med'], yerr=[[p['med'] - p['q1']], [p['q3'] - p['med']]], fmt=mk, color=col, ms=4.5,
                    mec='white', mew=0.5, elinewidth=0.7, capsize=0, ls='none', zorder=3,
                    label=None if lab in seen else lab)
        seen.add(lab)
    for e in ext:
        col, mk = _style(e)
        ax.plot(xs[e['run']], e['med'], mk, color=col, ms=7.5, mfc='none', mec=col, mew=0.8, ls='none', zorder=4)
    ax.axhline(1, color=INK2, lw=0.8, ls='--')
    ax.set_yscale('log')
    ax.set_ylim(5e-3, 20)
    ax.set_ylabel(r'median over k of $\lambda_r/\lambda_c$')
    h = [plt.Line2D([], [], marker=m, ls='none', color=c, ms=4.5, mec='white', mew=0.5) for k, lb, c, m in SERIES]
    l = [lb for k, lb, c, m in SERIES]
    h += [plt.Line2D([], [], marker='o', ls='none', color=INK2, mfc='none', ms=7.5, mew=0.8),
          plt.Line2D([], [], color=INK2, lw=0.8, ls='--')]
    l += [r'basis $+x_o,x_s,s_f$', r'$\lambda_r=\lambda_c$']
    ax.legend(h, l, loc='lower right', fontsize=6.5, handletextpad=0.3, borderaxespad=0.3)
    ax.set_title('(a)', loc='left', fontsize=9, pad=3)
    ax = axs[1]
    for p in pts:
        if p['Wc'] is None or p['U'] == 4:                       # U = 4t: no Mott pole to absorb
            continue
        col, mk = _style(p)
        ax.plot(xs[p['run']], p['Wr'] / p['Wc'], mk, color=col, ms=5, mec='white', mew=0.5, zorder=4 if p['U'] == 12 else 3)
    ax.axhline(1, color=INK2, lw=0.8, ls='--')
    ax.set_yscale('log')
    ax.set_ylim(5e-4, 300)
    ax.set_xlabel('hole doping x')
    ax.set_ylabel(r'$\sum_{\mathbf{k}}W_r\,/\sum_{\mathbf{k}}W_c$')
    ax.set_title('(b)', loc='left', fontsize=9, pad=3)
    fig.tight_layout(h_pad=0.6)
    save(fig, 'fig_closure')
    return pts, ext


def fig_rho():
    """Gap-edge rho = u_d/u_e (mean of the removal and addition pole nearest E_F) vs doping; x = 1/8 twisted 4x4 average."""
    rows = []
    for fn in sorted(glob.glob('results/ed2d_scan/*.npz')) + sorted(glob.glob('results/ed2d18/*.npz')):
        r = np.load(fn)
        if float(r['n']) == 1.0:
            continue
        P = analyze_rhoF.poles([fn], wmax=3.0)
        if not len(P):  # electron-only runs (no e, d seeds)
            continue
        ang, add, w, rho = P.T
        rem, ad = np.where(add == 0)[0], np.where(add == 1)[0]
        i, j = rem[np.argmin(np.abs(w[rem]))], ad[np.argmin(np.abs(w[ad]))]
        rows.append(dict(x=1 - float(r['n']), U=float(r['U']), tp=float(r['tp']), rho=(rho[i] + rho[j]) / 2,
                         lo=min(rho[i], rho[j]), hi=max(rho[i], rho[j])))
    tw = analyze_rhoF.poles(sorted(glob.glob('results/ed2d/L1_4_0_L2_0_4_tw*_tAA1_tAB1_tBB1_U8_n7.npz')), gmin=0.02)[:, 3]
    rows.append(dict(x=0.125, U=8.0, tp=0.0, rho=tw.mean(), lo=tw.mean() - tw.std(), hi=tw.mean() + tw.std()))
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw={'width_ratios': [1.6, 1]})
    for (tp, lab, col, mk, dx) in ((0.0, 't′ = 0', C[0], 'o', -0.002), (-0.3, 't′ = −0.3t', C[1], 's', 0.002)):
        s = sorted([q for q in rows if q['U'] == 8 and abs(q['tp'] - tp) < 1e-9], key=lambda q: q['x'])
        x = np.array([q['x'] for q in s]) + dx
        axs[0].errorbar(x, [q['rho'] for q in s], yerr=np.array([[q['rho'] - q['lo'], q['hi'] - q['rho']] for q in s]).T,
                        fmt=mk, color=col, ms=5, mec='white', mew=0.6, elinewidth=0.8, capsize=0, ls='none', label=lab)
    axs[0].set_xlabel('hole doping x')
    axs[0].set_ylabel(r'$\rho_F = u_d/u_e$ at the gap edge')
    axs[0].set_title('U = 8t', fontsize=9, loc='left', color=INK)
    axs[0].legend(loc='upper right', fontsize=7)
    s = sorted([q for q in rows if abs(q['x'] - 0.125) < 1e-6 and q['tp'] == 0.0], key=lambda q: q['U'])
    axs[1].errorbar([q['U'] for q in s], [q['rho'] for q in s], yerr=np.array([[q['rho'] - q['lo'], q['hi'] - q['rho']] for q in s]).T,
                    fmt='o', color=C[0], ms=5, mec='white', mew=0.6, elinewidth=0.8, capsize=0, ls='none')
    axs[1].set_xlabel('U / t')
    axs[1].set_title('x = 1/8, t′ = 0', fontsize=9, loc='left', color=INK)
    for ax in axs:
        ax.set_ylim(0, 0.8)
    save(fig, 'fig_rho')
    return rows


if __name__ == '__main__':
    fig_sigma()
    pts, ext = fig_closure()
    rows = fig_rho()
    with open('figures/fig_data.txt', 'w') as fh:
        fh.write('# fig_closure: x U tp N median q1 q3 of lam_n/lam_c (w0 = 0.3)\n')
        for p in sorted(pts, key=lambda p: (p['U'], p['tp'], p['x'], p['N'])):
            fh.write(f"{p['x']:.4f} {p['U']:g} {p['tp']:g} {p['N']} {p['med']:.4f} {p['q1']:.4f} {p['q3']:.4f} "
                     f"Wc={p['Wc']} Wr={p['Wr']}\n")
        fh.write('# fig_closure, basis e,d,xo,xs,sf: x U tp N median q1 q3\n')
        for p in sorted(ext, key=lambda p: (p['U'], p['tp'], p['x'], p['N'])):
            fh.write(f"{p['x']:.4f} {p['U']:g} {p['tp']:g} {p['N']} {p['med']:.4f} {p['q1']:.4f} {p['q3']:.4f}\n")
        fh.write('# fig_rho: x U tp rho lo hi\n')
        for q in sorted(rows, key=lambda q: (q['U'], q['tp'], q['x'])):
            fh.write(f"{q['x']:.4f} {q['U']:g} {q['tp']:g} {q['rho']:.4f} {q['lo']:.4f} {q['hi']:.4f}\n")
    print(open('figures/fig_data.txt').read())
