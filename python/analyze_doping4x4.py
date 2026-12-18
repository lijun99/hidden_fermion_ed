"""Doping and t' dependence of the antinodal self-energy pole and of the node-antinode contrast on the twisted 4x4 cluster.

Sets (results/ed2d_tw4x4, Hubbard U = 8): t' = -0.3 at x = 1/16 and 3/16 (one and three holes, spin0 pairs merged), 1/8, 1/4,
3/8, each on every twist available: the 3x3 grid (one twist per square-group class, completed by the square group; at x = 1/8
the other grid twists are symmetry copies and are skipped) plus, at x = 3/16 and 1/4, the six generic twists; and t' = 0 at
x = 1/8 on the six generic twists (also completed by the square group). Per set:
  - many-body gap of each twist (ritz_gap); twists with a gap below 0.02t (marked *) are left out;
  - hidden-pole momenta: single-pole share f1 >= 0.6, |s1| < 0.5t, lam_c >= 3 (see analyze_sigpole.py);
  - hottest momentum: lam_c, f1, pole position s1 and residue R1;
  - A_c(k, 0) (Lorentzian 0.1t and 0.2t) near the U = 0 Fermi surface, antinodal (0-15 deg) vs nodal (30-45 deg) windows.
Output: results/doping4x4.txt
  python python/analyze_doping4x4.py
"""
import glob

import numpy as np

from analyze_compress_nb import merge_spin0, poles
from analyze_sigpole import sigma_poles

TW_TP0 = ('0.6000_0.1000', '0.3750_0.1250', '0.3500_0.8500', '0.8750_0.1250', '0.2000_0.4000', '0.7750_0.4150')
SETS = [  # (label, file list, t', filling per spin)
    ("t'=-0.3, x=1/16 (one hole)", sorted(glob.glob('results/ed2d_tw4x4/*_tpm0.3_tAA1_tAB1_tBB1_U8_n8_7_s0.npz')), -0.3, 15 / 32),
    ("t'=-0.3, x=1/8", sorted(f for f in glob.glob('results/ed2d_tw4x4/*_tpm0.3_tAA1_tAB1_tBB1_U8_n7.npz')
                              if any(t in f for t in ('tw0.3333_0.3333', 'tw0.3333_1.0000', 'tw1.0000_1.0000'))), -0.3, 7 / 16),
    ("t'=-0.3, x=3/16 (three holes)", sorted(glob.glob('results/ed2d_tw4x4/*_tpm0.3_tAA1_tAB1_tBB1_U8_n7_6_s0.npz')), -0.3,
     13 / 32),
    ("t'=-0.3, x=1/4", sorted(glob.glob('results/ed2d_tw4x4/*_tpm0.3_tAA1_tAB1_tBB1_U8_n6.npz')), -0.3, 6 / 16),
    ("t'=-0.3, x=3/8", sorted(glob.glob('results/ed2d_tw4x4/*_tpm0.3_tAA1_tAB1_tBB1_U8_n5.npz')), -0.3, 5 / 16),
    ("t'=0, x=1/8 (generic twists)", [f'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw{t}_tAA1_tAB1_tBB1_U8_n7.npz' for t in TW_TP0], 0.0, 7 / 16),
]
D4 = ((1, 1, False), (-1, 1, False), (1, -1, False), (-1, -1, False), (1, 1, True), (-1, 1, True), (1, -1, True), (-1, -1, True))


def band(k, tp):
    return -2 * (np.cos(np.pi * k[0]) + np.cos(np.pi * k[1])) - 4 * tp * np.cos(np.pi * k[0]) * np.cos(np.pi * k[1])


def orbit_poles(r, ik, kind='c', tol=1e-9):
    """Spectrum of `kind` at momentum ik averaged over the square-group images of k that are momenta of the same run, i.e. over
    the operations that preserve the twist. A ground state that breaks these symmetries is one member of a degenerate set that
    Lanczos does not resolve (4x4, twist (1, 1), x = 1/8, t' = -0.3t); averaging over the images is the average over the set.
    For a symmetric ground state (images equal to 1e-8 on the imaginary axis) the spectrum at ik is returned unchanged. Ritz poles
    that coincide within tol are merged."""
    ks = r['ks']
    iks = set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())
    imgs = set()
    for sx, sy, swap in D4:
        k = np.array([ks[ik][1], ks[ik][0]] if swap else ks[ik]) * [sx, sy]
        j = np.where(np.abs(np.angle(np.exp(1j * (ks - k)))).sum(1) < 1e-6)[0]
        if len(j) and int(j[0]) in iks:
            imgs.add(int(j[0]))
    PW = [poles(r, j, kind) for j in sorted(imgs)]
    z = 1j * np.array([0.05, 0.2, 1.0])
    g = [(w[None, :] / (z[:, None] - p[None, :])).sum(1) for p, w in PW]
    if all(np.abs(gi - g[0]).max() <= 1e-8 * np.abs(g[0]).max() for gi in g):    # symmetric ground state: nothing to average
        return poles(r, ik, kind)
    P = np.concatenate([p for p, _ in PW])
    W = np.concatenate([w for _, w in PW]) / len(PW)
    o = np.argsort(P)
    P, W = P[o], W[o]
    grp = np.concatenate([[0], np.cumsum(np.diff(P) > tol)])
    return np.bincount(grp, weights=P * W) / np.bincount(grp, weights=W), np.bincount(grp, weights=W)


def file_rows(fn):
    r = merge_spin0(fn)
    if r is None:
        return None, None
    gap = float(r['ritz_gap'])
    if bool(r.get('spin0', False)):                          # merged pair: the smaller of the two gaps
        a, b = int(r['nup']), int(r['ndn'])
        gap = min(gap, float(np.load(fn.replace(f'_n{a}_{b}_s0', f'_n{b}_{a}_s0'))['ritz_gap']))
    rows = []
    for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
        P, W = orbit_poles(r, ik)
        W = W / W.sum()
        s, R = sigma_poles(P, W)
        c = R / (s ** 2 + 0.09)
        j = int(np.argmax(c))
        rows.append(dict(k=np.mod(r['ks'][ik] / np.pi + 1, 2) - 1, lam=c.sum(), f1=c[j] / c.sum(), s1=s[j], R1=R[j],
                         A1=(W * 0.1 / np.pi / (P ** 2 + 0.01)).sum(), A2=(W * 0.2 / np.pi / (P ** 2 + 0.04)).sum()))
    return gap, rows


def complete(rows):
    out = {}
    for x in rows:
        for sx, sy, swap in D4:
            k = np.array([x['k'][1], x['k'][0]] if swap else x['k']) * [sx, sy]
            k = np.mod(k + 1, 2) - 1
            out.setdefault(tuple(np.round(k, 4)), dict(x, k=k))
    return list(out.values())


def main():
    g = np.linspace(-np.pi, np.pi, 801)
    KX, KY = np.meshgrid(g, g)
    lines = [__doc__.strip().splitlines()[0], '']
    for label, files, tp, fill in SETS:
        gaps, rows = [], []
        for fn in files:
            gap, rs = file_rows(fn)
            if rs is None:
                continue
            tw = fn.split('/')[-1].split('_tw')[1][:13]
            gaps.append((tw, gap))
            if gap >= 0.02:                                  # nearly degenerate ground states are left out
                rows += rs
        if not rows:
            continue
        rows = complete(rows)
        mu0 = np.quantile(-2 * (np.cos(KX) + np.cos(KY)) - 4 * tp * np.cos(KX) * np.cos(KY), fill)
        hp = [x for x in rows if x['f1'] >= 0.6 and abs(x['s1']) < 0.5 and x['lam'] >= 3]
        h = max(rows, key=lambda x: x['lam'])
        lines.append(f'{label}: {len(rows)} momenta; gaps ' + ', '.join(f'{t} {g_:.3f}{"*" if g_ < 0.02 else ""}' for t, g_ in gaps))
        lines.append(f'   hidden-pole momenta: {len(hp)} ({len(hp) / len(rows):.1%}); hottest k ({h["k"][0]:+.2f},{h["k"][1]:+.2f}): '
                     f'lam_c {h["lam"]:.2f}, f1 {h["f1"]:.2f}, s1 {h["s1"]:+.2f}, R1 {h["R1"]:.2f}')
        for dEF in (0.5, 0.8):                               # widen the Fermi-surface window only if a window is empty
            win = {}
            for x in rows:
                if abs(band(x['k'], tp) - mu0) < dEF:
                    q = np.abs(x['k'])
                    ang = np.degrees(np.arctan2(q[1], q[0]))      # angle about Gamma: 0/90 deg axis, 45 diagonal
                    ang = min(ang, 90 - ang)
                    win.setdefault('AN' if ang < 15 else 'N' if ang >= 30 else 'mid', []).append(x)
            if 'AN' in win and 'N' in win:
                break
        if 'AN' in win and 'N' in win:
            m = lambda key, w: np.mean([x[key] for x in win[w]])
            lines.append(f'   A_c(0) antinodal {m("A1", "AN"):.3f} / nodal {m("A1", "N"):.3f} (eta 0.1): node/antinode '
                         f'{m("A1", "N") / m("A1", "AN"):.1f} (eta 0.1), {m("A2", "N") / m("A2", "AN"):.1f} (eta 0.2); '
                         f'lam_c antinodal {m("lam", "AN"):.2f}, nodal {m("lam", "N"):.2f}  [n = {len(win["AN"])}, {len(win["N"])}]')
        else:
            lines.append('   no momenta in the antinodal or nodal window near the U = 0 Fermi surface')
        lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    with open('results/doping4x4.txt', 'w') as fh:
        fh.write(txt + '\n')


if __name__ == '__main__':
    main()
