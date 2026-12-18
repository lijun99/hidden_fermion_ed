"""Doping evolution of the antinodal pseudogap on the twisted 4x4 cluster (U = 8t, t' = -0.3t) (replaces the former Table dopk).

(a) A_c(k, w) at the fixed antinodal momentum k = (0.08, 0.92)pi on the (1/3, 1/3) twist (Lorentzian eta = 0.05t), one curve per
    doping, offset vertically; ticks under each curve mark the Sigma_c poles with residue >= 0.1t^2 within 1.5t of mu (length
    1.2 offset units per t^2 of residue).
(b) Residue R_1 (left axis) and single-pole share f_1 (right axis) of the dominant low-energy Sigma_c pole at that momentum
    (largest contribution to lam_c(w0 = 0.3t), as in analyze_doping4x4.py).
(c) A_c(k, 0) at that momentum (Lorentzian 0.1t).
(d) Node-to-antinode contrast of A_c(k, 0) (Lorentzian 0.1t) near the U = 0 Fermi surface, |eps_k - mu0| < 0.5t (0.8t if a window is
    empty), antinodal 0-15 deg vs nodal 30-45 deg about Gamma (analyze_doping4x4.py functions), over every twist in results/ed2d_tw4x4
    at that doping, completed by the square group; twists with a many-body gap below 0.02t are left out (open symbol: with them,
    drawn only if it differs by more than 0.3; the data file lists both).
Open symbols in (b), (c): the (1/3, 1/3) twist at x = 1/4 has a many-body gap of 0.019t, below the 0.02t cutoff.
Shading: 3/16 < x < 1/4, where the antinodal suppression ends (as in fig_incoh).

  python python/make_fig_dopk.py   -> figures/fig_dopk.pdf (+ .png), figures/fig_dopk_data.txt
"""
import glob

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import analyze_doping4x4 as AD
from analyze_compress_nb import merge_spin0, poles
from analyze_sigpole import sigma_poles
from make_figs import C, INK, INK2, save

KT, GMIN, ETA, WIN = np.array([0.08, 0.92]), 0.02, 0.05, 1.5
TW = 'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw0.3333_0.3333_tpm0.3_tAA1_tAB1_tBB1_U8{}.npz'
DOPS = [(1 / 16, '1/16', '_n8_7_s0'), (1 / 8, '1/8', '_n7'), (3 / 16, '3/16', '_n7_6_s0'), (1 / 4, '1/4', '_n6'), (3 / 8, '3/8', '_n5')]
T4 = 'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw*_tpm0.3_tAA1_tAB1_tBB1_U8{}.npz'
SEQ = ['#9cc3ee', '#5d9be0', '#2a78d6', '#1c579f', '#10335f']     # one hue (the paper's blue), light -> dark with doping


def fold(k):
    return np.sort(np.abs(np.mod(np.asarray(k) + 1, 2) - 1))


def antinode(tag):
    fn = TW.format(tag)
    r = merge_spin0(fn)
    gap = float(r['ritz_gap'])
    if bool(r.get('spin0', False)):
        a, b = int(r['nup']), int(r['ndn'])
        gap = min(gap, float(np.load(fn.replace(f'_n{a}_{b}_s0', f'_n{b}_{a}_s0'))['ritz_gap']))
    iks = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
    ik = min(iks, key=lambda i: np.abs(fold(r['ks'][i] / np.pi) - np.sort(KT)).sum())
    P, W = poles(r, ik, 'c')
    W = W / W.sum()
    s, R = sigma_poles(P, W)
    c = R / (s ** 2 + 0.09)
    j = int(np.argmax(c))
    return dict(k=r['ks'][ik] / np.pi, gap=gap, P=P, W=W, s=s, R=R, lam=c.sum(), f1=c[j] / c.sum(), s1=s[j], R1=R[j],
                A0=(W * 0.1 / np.pi / (P ** 2 + 0.01)).sum())


def contrast(files, tp, fill, gmin):
    rows, used, out = [], 0, 0
    for fn in files:
        gap, rs = AD.file_rows(fn)
        if rs is None:
            continue
        if gap >= gmin:
            rows += rs
            used += 1
        else:
            out += 1
    rows = AD.complete(rows)
    g = np.linspace(-np.pi, np.pi, 801)
    KX, KY = np.meshgrid(g, g)
    mu0 = np.quantile(-2 * (np.cos(KX) + np.cos(KY)) - 4 * tp * np.cos(KX) * np.cos(KY), fill)
    for dEF in (0.5, 0.8):
        win = {}
        for x in rows:
            if abs(AD.band(x['k'], tp) - mu0) < dEF:
                q = np.abs(x['k'])
                ang = np.degrees(np.arctan2(q[1], q[0]))
                ang = min(ang, 90 - ang)
                win.setdefault('AN' if ang < 15 else 'N' if ang >= 30 else 'mid', []).append(x)
        if 'AN' in win and 'N' in win:
            break
    return dict(r=np.mean([x['A1'] for x in win['N']]) / np.mean([x['A1'] for x in win['AN']]), dEF=dEF, nAN=len(win['AN']),
                nN=len(win['N']), used=used, out=out)


def main():
    sets = {lab: (files, tp, fill) for lab, files, tp, fill in AD.SETS}
    keys = [k for k in sets if k.startswith("t'=-0.3")]
    data = []
    for (x, xs, tag), key in zip(DOPS, keys):
        d = antinode(tag)
        _, tp, fill = sets[key]
        files = sorted(glob.glob(T4.format(tag)))                         # every twist at this doping
        cg, ca = contrast(files, tp, fill, GMIN), contrast(files, tp, fill, 0.0)
        d.update(x=x, xs=xs, NAN=cg['r'], NAN_all=ca['r'], cg=cg, ca=ca)
        data.append(d)

    w = np.linspace(-WIN, WIN, 1201)
    fig = plt.figure(figsize=(7.0, 3.3))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1], hspace=0.42, wspace=0.32)
    ax = fig.add_subplot(gs[:, 0])
    off = 4.0
    for i, d in enumerate(data):
        A = (d['W'][:, None] * (ETA / np.pi) / ((w[None, :] - d['P'][:, None]) ** 2 + ETA ** 2)).sum(0)
        y0 = i * off
        ax.plot(w, y0 + np.minimum(A, off * 0.95), color=SEQ[i], lw=1.4, zorder=3)
        ax.axhline(y0, color=INK2, lw=0.4, alpha=0.5, zorder=1)
        sel = (np.abs(d['s']) < WIN) & (d['R'] >= 0.1)
        for sc, rc in zip(d['s'][sel], d['R'][sel]):
            ax.plot([sc, sc], [y0, y0 - 1.2 * rc], color=C[2], lw=1.6, zorder=4, solid_capstyle='butt')
        ax.text(WIN - 0.03, y0 + 0.25 * off, f'$x={d["xs"]}$', ha='right', va='bottom', fontsize=7.5, color=INK)
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    ax.set_xlim(-WIN, WIN)
    ax.set_ylim(-2.0, off * len(data))
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel(r'$\omega-\mu$ ($t$)')
    ax.set_ylabel(r'$A_c(\mathbf{k},\omega)$, offset')
    ax.set_title('(a)', fontsize=9, loc='left', color=INK)
    ax.plot([], [], color=C[2], lw=1.6, label=r'$\Sigma_c$ poles ($\propto R_j$)')
    ax.legend(fontsize=7, loc='upper left', handlelength=1.0, borderaxespad=0.2)

    X = np.array([d['x'] for d in data])
    ok = np.array([d['gap'] >= GMIN for d in data])
    panels = [('(b)', r'$R_1$ ($t^2$)', np.array([d['R1'] for d in data])),
              ('(c)', r'$A_c(\mathbf{k},0)$', np.array([d['A0'] for d in data])),
              ('(d)', 'N/AN contrast', np.array([d['NAN'] for d in data]))]
    for row, (lab, ylab, Y) in enumerate(panels):
        a = fig.add_subplot(gs[row, 1])
        a.axvspan(3 / 16, 1 / 4, color=INK2, alpha=0.10, lw=0, zorder=0)
        a.plot(X, Y, color=C[0], lw=1.0, zorder=1)
        okp = ok if lab != '(d)' else np.ones(len(X), bool)
        for xi, yi, o in zip(X, Y, okp):
            a.plot(xi, yi, 'o', ms=5, color=C[0], mfc=C[0] if o else 'white', mec=C[0] if not o else 'white', mew=0.8, zorder=2)
        if lab == '(b)':                                   # f_1 on a right axis: the doping trend of the single-pole share
            aR = a.twinx()
            F = np.array([d['f1'] for d in data])
            aR.plot(X, F, color=C[1], lw=1.0, zorder=1)
            for xi, yi, o in zip(X, F, ok):
                aR.plot(xi, yi, 's', ms=4.5, color=C[1], mfc=C[1] if o else 'white', mec=C[1] if not o else 'white', mew=0.8,
                        zorder=2)
            aR.set_ylim(0, 1.05)
            aR.set_ylabel(r'$f_1$', fontsize=8, color=C[1])
            aR.tick_params(axis='y', colors=C[1], labelsize=7)
            aR.spines['right'].set_visible(True)
            aR.spines['right'].set_color(C[1])
            aR.grid(False)
            a.set_ylabel(ylab, fontsize=8, color=C[0])
            a.tick_params(axis='y', colors=C[0])
        if lab == '(d)':
            a.axhline(1, color=INK2, lw=0.7, ls='--', zorder=0)
            for dd in data:
                if dd['cg']['out'] and abs(dd['NAN_all'] - dd['NAN']) > 0.3:
                    a.plot(dd['x'], dd['NAN_all'], 'o', ms=5, mfc='white', mec=C[0], mew=0.8, zorder=2)
        if lab != '(b)':
            a.set_ylabel(ylab, fontsize=8)
        a.set_ylim(0, None)
        a.set_xticks([1 / 16, 1 / 8, 3 / 16, 1 / 4, 3 / 8])
        a.set_xticklabels(['1/16', '1/8', '3/16', '1/4', '3/8'] if row == 2 else [])
        a.set_title(lab, fontsize=9, loc='left', color=INK, pad=2)
        if row == 2:
            a.set_xlabel('hole doping $x$')
    save(fig, 'fig_dopk')

    lines = [__doc__.strip().splitlines()[0], '',
             f'{"x":>5s} {"k/pi":>14s} {"gap":>6s} {"lam_c":>6s} {"f1":>5s} {"s1":>6s} {"R1":>5s} {"A_c(k,0)":>8s} {"N/AN":>5s} {"N/AN(all)":>9s}  contrast window (gap>=0.02 / all)']
    for d in data:
        lines.append(f'{d["xs"]:>5s} ({d["k"][0]:+.2f},{d["k"][1]:+.2f}) {d["gap"]:6.3f} {d["lam"]:6.2f} {d["f1"]:5.2f} {d["s1"]:+6.2f} '
                     f'{d["R1"]:5.2f} {d["A0"]:8.3f} {d["NAN"]:5.1f} {d["NAN_all"]:9.1f}  twists {d["cg"]["used"]} (+{d["cg"]["out"]} left out), '
                     f'dEF {d["cg"]["dEF"]}, n_AN {d["cg"]["nAN"]}, n_N {d["cg"]["nN"]} / dEF {d["ca"]["dEF"]}, n_AN {d["ca"]["nAN"]}, n_N {d["ca"]["nN"]}')
    with open('figures/fig_dopk_data.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
