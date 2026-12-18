"""Robustness of the paper's low-energy measures to the probe width w0, the window Lam, the broadening and the gap cutoff.

(A) {e,d} closure (runs of the closure figure, U >= 8t): range over runs of the median over k of lam_r/lam_c at
    w0 = 0.1, 0.2, 0.3, 0.5t, and of sum_k W_r / sum_k W_c at Lam = 0.25, 0.5, 1.0t (w0 = 0.3t for the band choice),
    grouped as half filling, one hole (x = 1/16) and doped (x >= 1/9).
(B) Twisted 4x4, U = 8t, t' = -0.3t, the doping sets of analyze_doping4x4.py, per gap cutoff 0, 0.02, 0.05t:
    number of hidden-pole momenta (f1 >= 0.6, |s1| < 0.5t, lam_c >= 3) and f1 at the antinodal momentum (0.08,-0.92) of the
    (1/3,1/3) twist, both at w0 = 0.1, 0.2, 0.3, 0.5t; median participation ratio N_p at the same w0; and the node-to-antinode
    contrast of A_c(k, 0) at broadening 0.05, 0.1, 0.2t.
  python dev/robustness.py [--out results/robustness.txt]
"""
import argparse
import glob
import os
import sys

import numpy as np

_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
from analyze_closure import measures  # noqa: E402
from analyze_compress_nb import merge_spin0, poles  # noqa: E402
from analyze_sigpole import sigma_poles  # noqa: E402
import analyze_doping4x4 as d4  # noqa: E402
from make_figs import _style  # noqa: E402

W0S = (0.1, 0.2, 0.3, 0.5)
LAMS = (0.25, 0.5, 1.0)
ETAS = (0.05, 0.1, 0.2)
GAPS = (0.0, 0.02, 0.05)


def closure_rows():
    files = sorted(glob.glob('results/ed2d_scan/*.npz')) + sorted(glob.glob('results/ed2d18/*.npz')) \
        + sorted(glob.glob('results/ed2d_sf/*.npz'))
    out = []
    for fn in files:
        r = merge_spin0(fn)
        if r is None or not all(any(f'P_m_0_{x}_{t}' in r for t in ('cos', 'exp')) for x in ('e', 'd')):
            continue
        p = dict(x=1 - float(r['n']), U=float(r['U']), tp=float(r.get('tp', 0.0)))
        if not _style(p) or p['x'] > 0.39 or p['U'] < 8:
            continue
        both = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
        for w0 in W0S:
            ms = [measures(r, ik, ('e', 'd'), w0, list(LAMS)) for ik in both]
            p[f'med{w0:g}'] = float(np.median([m['lam_n'] / m['lam_c'] for m in ms]))
            if w0 == 0.3 and len(both) == len(r['ks']):
                for lam in LAMS:
                    p[f'W{lam:g}'] = sum(m[f'Wn{lam:g}'] for m in ms) / sum(m[f'Wc{lam:g}'] for m in ms)
                    p[f'Wc{lam:g}'] = sum(m[f'Wc{lam:g}'] for m in ms)
        p['run'] = os.path.basename(fn)
        out.append(p)
    return out


def rng(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return f'{min(v):.2f}-{max(v):.2f}' if v else '--'


def kd_rows(fn):
    """Per k on one twisted run: the pole decomposition of Sigma_c and the Fermi-level weight at each broadening."""
    r = merge_spin0(fn)
    gap = float(r['ritz_gap'])
    if bool(r.get('spin0', False)):
        a, b = int(r['nup']), int(r['ndn'])
        gap = min(gap, float(np.load(fn.replace(f'_n{a}_{b}_s0', f'_n{b}_{a}_s0'))['ritz_gap']))
    rows = []
    for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
        P, W = d4.orbit_poles(r, ik)
        W = W / W.sum()
        s, R = sigma_poles(P, W)
        row = dict(k=np.mod(r['ks'][ik] / np.pi + 1, 2) - 1, tw=os.path.basename(fn).split('_tw')[1][:13])
        for w0 in W0S:
            c = R / (s ** 2 + w0 ** 2)
            j = int(np.argmax(c))
            row[f'lam{w0:g}'], row[f'f1{w0:g}'], row[f's1{w0:g}'] = c.sum(), c[j] / c.sum(), s[j]
            row[f'Np{w0:g}'] = c.sum() ** 2 / (c ** 2).sum()
        for eta in ETAS:
            row[f'A{eta:g}'] = (W * eta / np.pi / (P ** 2 + eta ** 2)).sum()
        rows.append(row)
    return gap, rows


def contrast(rows, tp, fill, eta):
    g = np.linspace(-np.pi, np.pi, 801)
    KX, KY = np.meshgrid(g, g)
    mu0 = np.quantile(-2 * (np.cos(KX) + np.cos(KY)) - 4 * tp * np.cos(KX) * np.cos(KY), fill)
    for dEF in (0.5, 0.8):
        win = {}
        for x in rows:
            if abs(d4.band(x['k'], tp) - mu0) < dEF:
                q = np.abs(x['k'])
                ang = np.degrees(np.arctan2(q[1], q[0]))
                ang = min(ang, 90 - ang)
                win.setdefault('AN' if ang < 15 else 'N' if ang >= 30 else 'mid', []).append(x)
        if 'AN' in win and 'N' in win:
            return np.mean([x[f'A{eta:g}'] for x in win['N']]) / np.mean([x[f'A{eta:g}'] for x in win['AN']])
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/robustness.txt')
    a = ap.parse_args()
    L = [__doc__.strip().splitlines()[0], '']

    L.append('(A) {e,d} closure, U >= 8t: range over runs of median_k lam_r/lam_c and of sum W_r/sum W_c')
    pts = closure_rows()
    groups = [('x=0', lambda p: p['x'] < 1e-6), ('x=1/16', lambda p: abs(p['x'] - 1 / 16) < 1e-6),
              ('x>=1/9', lambda p: p['x'] > 0.1)]
    L.append(f'{"group":8s} {"runs":>4s} ' + ' '.join(f'{"w0=" + format(w, "g"):>11s}' for w in W0S)
             + ' ' + ' '.join(f'{"W(" + format(l, "g") + ")":>11s}' for l in LAMS))
    for lab, sel in groups:
        g = [p for p in pts if sel(p)]
        L.append(f'{lab:8s} {len(g):4d} ' + ' '.join(f'{rng([p[f"med{w:g}"] for p in g]):>11s}' for w in W0S)
                 + ' ' + ' '.join(f'{rng([p.get(f"W{l:g}") for p in g]):>11s}' for l in LAMS))
    L.append('per run: x U tp | median lam_r/lam_c at w0 | W_r/W_c at Lam | sum W_c(0.5)')
    for p in sorted(pts, key=lambda p: (p['x'], p['U'], p['tp'])):
        L.append(f"  {p['x']:.4f} U{p['U']:g} tp{p['tp']:+.1f} " + ' '.join(f"{p[f'med{w:g}']:.2f}" for w in W0S) + ' | '
                 + ' '.join(f"{p.get(f'W{l:g}', float('nan')):.2f}" for l in LAMS) + f" | {p.get('Wc0.5', float('nan')):.3f} {p['run']}")
    xo = [p for p in pts if abs(p['x'] - 0.125) < 1e-6 and p['tp'] < 0 and '4_0_L2_0_4_bc' in p['run']]
    for p in xo:
        L.append(f'  4x4 x=1/8 tp=-0.3 outlier run {p["run"]}: ' + ', '.join(f'w0={w:g} {p[f"med{w:g}"]:.2f}' for w in W0S))
    L.append('')

    L.append("(B) twisted 4x4, U=8t, t'=-0.3t")
    for label, files, tp, fill in d4.SETS:
        if tp == 0.0:
            continue
        data = [kd_rows(fn) for fn in files]
        L.append(f'{label}: twist gaps ' + ', '.join(f'{rs[0]["tw"]} {g:.3f}' for g, rs in data if rs))
        for gmin in GAPS:
            rows = [x for g, rs in data if g >= gmin for x in rs]
            if not rows:
                L.append(f'  gap >= {gmin:g}: no twist')
                continue
            rows_c = d4.complete(rows)
            hp = {w: sum(1 for x in rows_c if x[f'f1{w:g}'] >= 0.6 and abs(x[f's1{w:g}']) < 0.5 and x[f'lam{w:g}'] >= 3)
                  for w in W0S}
            an = [x for x in rows if x['tw'] == '0.3333_0.3333' and np.allclose(np.abs(x['k']), [0.0833, 0.9167], atol=0.02)]
            L.append(f'  gap >= {gmin:g}: {len(rows_c)} momenta; hidden-pole momenta ' + ', '.join(f'w0={w:g}: {hp[w]}' for w in W0S))
            L.append('    median N_p ' + ', '.join(f'w0={w:g}: {np.median([x[f"Np{w:g}"] for x in rows_c]):.1f}' for w in W0S))
            if an:
                L.append('    antinode (1/3,1/3) twist f1 ' + ', '.join(f'w0={w:g}: {np.mean([x[f"f1{w:g}"] for x in an]):.2f}' for w in W0S))
            L.append('    node/antinode contrast ' + ', '.join(f'eta={e:g}: {contrast(rows_c, tp, fill, e):.1f}' for e in ETAS))
        L.append('')
    txt = '\n'.join(L)
    print(txt)
    with open(a.out, 'w') as fh:
        fh.write(txt + '\n')


if __name__ == '__main__':
    main()
