"""Weight of the chain levels xi_n in poles of Sigma_c and G_c, and the chain coefficients (paper Fig. fig:chainweight).

Pole of Sigma_c (zero of G_c): eigenvector chi_j of the doorway chain T' (T without the electron site), weight Z_n = chi_j(n)^2 on xi_n,
n >= 1, Z_1 = w (Appendix app:sumrules). Pole of G_c: eigenvector psi_j of T, Z_n = psi_j(n)^2, n >= 0, Z_0 = Z_c.
n_50: first level at which the cumulative weight reaches 1/2. Twisted 4x4 cluster, twist (1/3, 1/3), U = 8t, t' = -0.3t; dashed:
periodic 4x4, t' = 0, x = 0, k = (0, pi). Shading in (a)-(d): n > 100, where the finite chains (170-350 levels) end.
  (a) antinode k = (0.08, -0.92) pi: Mott pole (x = 0) and pseudogap pole (x = 1/8), weights summed over (xi_1, xi_2), (xi_3, xi_4), ...
  (b) the same, cumulative
  (c) x = 1/8, cumulative: G_c pole nearest mu with Z_c > 0.05 at the node k = (0.58, -0.42) pi, the pole of Sigma_c there, a weak
      pole off the antinode, k = (-0.92, -0.42) pi, and the antinodal pole
  (d) antinode, x = 1/8, 1/4, 3/8 (x = 3/8 beyond the end of the antinodal suppression, 3/16 < x < 1/4), cumulative: the
      pole of Sigma_c (solid) and the G_c pole nearest mu with Z_c > 0.05 (dashed)
  (e), (f) a_n, b_n for n <= 20: the two half-filling chains, the x = 1/8 antinodal chain, and the range of the other four doped
      chains, and the x = 3/8 antinodal chain; filled symbols even n, open symbols odd n.
A pole of Sigma_c is the one within t of mu with the largest contribution c_j = R_j / (s_j^2 + w_0^2), w_0 = 0.3t, to lambda_c.
  python python/make_fig_chainweight.py     (run from the repository root; writes figures/fig_chainweight.{pdf,png})
"""
import functools

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from make_figs import C, INK2, save
from analyze_cf import lanczos_measure
from analyze_compress_nb import merge_spin0, poles

TW = 'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw0.3333_0.3333_tpm0.3_tAA1_tAB1_tBB1_U8_n%d.npz'   # n = electrons per spin
X0 = 'results/closure_nn/L1_4_0_L2_0_4_tw0.3333_0.3333_tpm0.3_U8_n8.npz'                  # x = 0, same twist and t'
PH = 'results/ed2d_allk/L1_4_0_L2_0_4_bc+1+1_tAA1_tAB1_tBB1_U8_n8.npz'                    # x = 0, periodic, t' = 0
AN, NODE, OFF = 2, 7, 11                                                                  # momentum indices on the twisted grid


def clean(P, W, cut=1e-12):
    """Sort, normalize, drop zero weights, merge degenerate poles."""
    P = np.asarray(P, float); W = np.asarray(W, float)
    o = np.argsort(P); P, W = P[o], W[o]; W = W / W.sum()
    k = W > cut; P, W = P[k], W[k]
    g = np.concatenate([[0], np.cumsum(np.diff(P) > 1e-7)])
    return np.array([P[g == i].mean() for i in range(g[-1] + 1)]), np.bincount(g, weights=W)


def spectrum(src, ik):
    if src == X0:                                  # stored Lanczos chains of the removal and addition parts
        r = np.load(src); P, W = [], []
        for s in 'mp':
            al, be, n2 = r[f'al_{s}_{ik}'], r[f'be_{s}_{ik}'], float(r[f'n2_{s}_{ik}'])
            n = len(al); T = np.diag(al) + np.diag(be[:n - 1], 1) + np.diag(be[:n - 1], -1)
            ev, Y = np.linalg.eigh(T); P.append(ev - float(r['mu'])); W.append(n2 * Y[0]**2)
        return clean(np.concatenate(P), np.concatenate(W))
    r = merge_spin0(src); P, W = poles(r, ik, 'c')
    return clean(P, W)


@functools.lru_cache(maxsize=None)
def chain(src, ik):
    a, b = lanczos_measure(*spectrum(src, ik)); D = len(a)
    T = np.diag(a) + np.diag(b[:D - 1], 1) + np.diag(b[:D - 1], -1)
    return T, b[0]


def sigma_pole(src, ik):
    T, V = chain(src, ik)
    s, X = np.linalg.eigh(T[1:, 1:])
    R = V**2 * X[0]**2
    i = int(np.argmax(np.where(np.abs(s) < 1.0, R / (s**2 + 0.09), -1)))
    return np.concatenate([[0.0], X[:, i]**2]), f'$s={s[i]:+.2f}t$, $w={X[0, i]**2:.2g}$'


def gc_pole(src, ik, zmin=0.05):
    T, V = chain(src, ik)
    E, U = np.linalg.eigh(T)
    ok = np.where(U[0]**2 > zmin)[0]; j = ok[np.argmin(np.abs(E[ok]))]
    return U[:, j]**2, f'$\\omega={E[j]:+.2f}t$, $Z_c={U[0, j]**2:.2f}$'


INK = '#1f1f1e'
PH_BLUE, VIOLET = '#0e3d7e', '#6a4ce2'
ST = {   # name: (weights, label, color, linestyle)
    'mott_ph': (sigma_pole(PH, 2), "Mott, $t'=0$", PH_BLUE, '--'),
    'mott': (sigma_pole(X0, AN), "Mott, $t'=-0.3t$", C[0], '-'),
    'pg': (sigma_pole(TW % 7, AN), 'pseudogap, $x=1/8$', C[1], '-'),
    'arc': (gc_pole(TW % 7, NODE), '$G_c$ pole, node', INK, '-'),
    'node': (sigma_pole(TW % 7, NODE), '$\\Sigma_c$ pole, node', C[2], '-'),
    'off': (sigma_pole(TW % 7, OFF), '$\\Sigma_c$ pole, off antinode', C[2], '--'),
    'x14': (sigma_pole(TW % 6, AN), '$x=1/4$', VIOLET, '-'),
    'x38': (sigma_pole(TW % 5, AN), '$x=3/8$', INK2, '-'),
    'g18': (gc_pole(TW % 7, AN), '$G_c$ pole, $x=1/8$', C[1], '--'),
    'g14': (gc_pole(TW % 6, AN), '$G_c$ pole, $x=1/4$', VIOLET, '--'),
    'g38': (gc_pole(TW % 5, AN), '$G_c$ pole, $x=3/8$', INK2, '--'),
}
HALF = [(PH, 2, PH_BLUE, '--', "$x=0$, $t'=0$"), (X0, AN, C[0], '-', "$x=0$, $t'=-0.3t$")]
PG_CHAIN = (TW % 7, AN)
OTHER_DOPED = [(TW % 7, NODE), (TW % 7, OFF), (TW % 6, AN), (TW % 5, AN)]
M = 20
OFFS = {'mott_ph': (-13, 3), 'off': (5, -17), 'g18': (-15, 1), 'g14': (-5, 5), 'g38': (5, -3)}            # n_50 label offsets (points) where the default would collide


def coefs(src, ik):
    T, V = chain(src, ik)
    return np.diag(T), np.diag(T, 1)


def symlog_x(A):
    A.set_xscale('symlog', linthresh=10, linscale=1.3); A.set_xlim(0, 400)
    A.set_xticks([0, 2, 4, 6, 8, 10, 30, 100, 300])
    A.set_xticklabels(['0', '2', '4', '6', '8', '10', '30', '100', '300'])
    A.axvspan(100, 400, color='#efefec', zorder=0, lw=0)


def cumulative(A, keys, title):
    for k in keys:
        (Z, lab), name, c, ls = ST[k]
        cum = np.cumsum(Z); m50 = int(np.searchsorted(cum, 0.5))
        A.plot(np.arange(len(Z)), cum, ls, color=c, lw=1.5, label=name)
        A.plot([m50], [cum[m50]], 'o', ms=4, color=c, mec='white', mew=0.8, zorder=5)
        A.annotate(f'{m50}', (m50, cum[m50]), xytext=OFFS.get(k, (4, -9)), textcoords='offset points', fontsize=7, color=INK)
        print(f'{title} | {name}: {lab}, n50 = {m50}, D = {len(Z)}')
    A.set_ylim(0, 1.38); A.set_yticks([0, 0.25, 0.5, 0.75, 1]); A.axhline(0.5, color=INK2, lw=0.5, zorder=1)
    A.set_ylabel('cumulative $Z_n$'); A.set_xlabel('chain level $n$'); A.set_title(title, loc='left', fontsize=8)
    symlog_x(A)
    A.legend(loc='upper left', ncol=2, handlelength=1.8, borderaxespad=0.1, columnspacing=1.0)


def coef_panel(A, key, title, ylab, extra=()):
    m = np.arange(M + 1); ev = m % 2 == 0
    Y = np.array([coefs(*c)[key][:M + 1] for c in OTHER_DOPED])
    A.fill_between(m, Y.min(0), Y.max(0), color=C[1], alpha=0.2, lw=0, label='other doped chains (range)')
    lines = [(PG_CHAIN[0], PG_CHAIN[1], C[1], '-', 'antinodal chain, $x=1/8$')] + [(h[0], h[1], h[2], h[3], h[4]) for h in HALF] + list(extra)
    for src, ik, c, ls, name in lines:
        y = coefs(src, ik)[key][:M + 1]
        A.plot(m, y, ls, color=c, lw=1.0, label=name)
        A.plot(m[ev], y[ev], 'o', ms=3.2, color=c, mec=c)
        A.plot(m[~ev], y[~ev], 'o', ms=3.2, mfc='white', mec=c, mew=0.9)
    A.set_xlim(-0.5, M + 0.5); A.set_xticks(range(0, M + 1, 2))
    A.set_xlabel('chain level $n$'); A.set_ylabel(ylab); A.set_title(title, loc='left', fontsize=8)
    return coefs(*PG_CHAIN)[key]


def main():
    plt.rcParams.update({'font.size': 8, 'legend.fontsize': 7})
    fig, ax = plt.subplots(3, 2, figsize=(7.0, 6.9), layout='constrained')
    # (a) profiles of the Mott and pseudogap poles: pairs (xi_1, xi_2), (xi_3, xi_4), ... (poles of Sigma_c have no m = 0 weight)
    A = ax[0, 0]
    for k in ('mott_ph', 'mott', 'pg'):
        (Z, lab), name, c, ls = ST[k]
        m2 = (len(Z) - 1) // 2 * 2
        A.plot(np.arange(1, m2, 2) + 0.5, Z[1:m2:2] + Z[2:m2 + 1:2], ls, color=c, lw=1.2, label=name)
    A.set_yscale('log'); A.set_ylim(1e-7, 1.5); A.set_ylabel('$Z_n+Z_{n+1}$ ($n$ odd)')
    A.set_xlabel('chain level $n$'); A.set_title('(a) Mott and pseudogap poles, antinode', loc='left', fontsize=8)
    symlog_x(A); A.legend(loc='lower left', handlelength=1.8, borderaxespad=0.2)
    cumulative(ax[0, 1], ('mott_ph', 'mott', 'pg'), '(b) cumulative content, $n_{50}$ labeled')
    cumulative(ax[1, 0], ('arc', 'pg', 'node', 'off'), '(c) $x=1/8$: pole of $G_c$ and poles of $\\Sigma_c$')
    cumulative(ax[1, 1], ('pg', 'x14', 'x38', 'g18', 'g14', 'g38'), '(d) antinode vs doping: poles of $\\Sigma_c$ and $G_c$')
    H = [Line2D([], [], color=c, lw=1.5) for c in (C[1], VIOLET, INK2)] + \
        [Line2D([], [], color=INK, lw=1.2, ls=ls) for ls in ('-', '--')]
    ax[1, 1].legend(H, ['$x=1/8$', '$x=1/4$', '$x=3/8$', '$\\Sigma_c$ pole', '$G_c$ pole'], loc='upper left', ncol=3,
                    handlelength=1.8, borderaxespad=0.1, columnspacing=1.0)
    ax[1, 0].get_legend().get_texts()[1].set_text('$\\Sigma_c$ pole, antinode')
    a38 = coefs(TW % 5, AN)[0]
    X38_CHAIN = [(TW % 5, AN, INK2, '-', 'antinodal chain, $x=3/8$')]
    a = coef_panel(ax[2, 0], 0, '(e) levels $a_n$', '$a_n/t$', extra=X38_CHAIN)
    ax[2, 0].set_ylim(-3.2, 8.7)
    ax[2, 0].annotate('$a_0$', (0, a[0]), xytext=(5, -4), textcoords='offset points', fontsize=7)
    ax[2, 0].annotate('$a_1=\\varepsilon_{\\tilde q}$', (1, a38[1]), xytext=(6, -1), textcoords='offset points', fontsize=7)
    b = coef_panel(ax[2, 1], 1, '(f) links $b_n$', '$b_n/t$', extra=X38_CHAIN)
    ax[2, 1].annotate('$b_0=V$', (0, b[0]), xytext=(6, -11), textcoords='offset points', fontsize=7)
    ax[2, 1].annotate('$b_1$', (1, b[1]), xytext=(-6, 7), textcoords='offset points', fontsize=7)
    ax[2, 1].set_ylim(2.0, 20.0)
    ax[2, 1].legend(loc='lower right', handlelength=1.8, borderaxespad=0.2)
    save(fig, 'fig_chainweight')


if __name__ == '__main__':
    main()
