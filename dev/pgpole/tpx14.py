"""t' test of how phi leaves (pgpole_notes.tex, Sec. "How phi leaves"): twisted 4x4, U = 8t, x = 1/4, t' = -0.2, -0.3, -0.4t.

The free-band van Hove doping x_vH(t') = 0.17, 0.27, 0.42 moves across the fixed x = 1/4. If the loss of phi follows the
Fermi-surface topology, strong phi should be rare at t' = -0.2t (x past x_vH) and common at -0.4t; if it follows the doorway
level, P(strong) should depend on eps_q~ - mu alone, whatever t'. Inputs: dev/jobs/run_tpx14.sh (twist20_sym.py, nine twists per
t', G_c at all k + S^+(p)), local copy in results/ed2d_tpx14/{ed2d_sym_tw20, ed2d_spinq_tw20}. Phi, threshold and spin numbers as
unbind.py (clean ground states only). The t' = -0.3 runs repeat the stored ed2d.py runs of the U scan; section 0 compares them.
  python tpx14.py [--nproc 6]      (rows -> results/pgpole/tpx14_rows.json, report tpx14.txt, figure fig_tpx14.{pdf,png})
  python tpx14.py --report
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pg_util import OUT, RES  # noqa: E402
import unbind  # noqa: E402
from unbind import STRONG, clean, qdist  # noqa: E402
from phi_twist import distinct  # noqa: E402

BASE = 'ed2d_tpx14'
GDIR, SDIR = f'{BASE}/ed2d_sym_tw20', f'{BASE}/ed2d_spinq_tw20'
TPS = (-0.2, -0.3, -0.4)
BINS = [(2.5, 4.0), (4.0, 4.6), (4.6, 5.2), (5.2, 5.8), (5.8, 6.5), (6.5, 9.0)]


def xvh(tp, L=1200):
    k = np.linspace(-np.pi, np.pi, L, endpoint=False)
    kx, ky = np.meshgrid(k, k)
    e = -2 * (np.cos(kx) + np.cos(ky)) - 4 * tp * np.cos(kx) * np.cos(ky)
    return 1 - 2 * np.mean(e < 4 * tp)


def tpof(b):
    return -float(b.split('_tpm')[1].split('_')[0])


def run(nproc):
    F = sorted(glob.glob(os.path.join(RES, GDIR, '*_U8_n6.npz')))
    print(len(F), 'runs', flush=True)
    rows, spin, err = [], [], []
    with Pool(nproc) as pool:
        for res in pool.imap_unordered(unbind.work, [(f, SDIR) for f in F]):
            if 'error' in res:
                err.append([res['file'], res['error']])
                print('ERROR', res['file'], res['error'], flush=True)
                continue
            for d in res['rows']:
                d['tp'] = tpof(res['file'])
            rows += res['rows']
            if res['spin'] is not None and res['rows']:
                d0 = res['rows'][0]
                spin.append(dict(file=res['file'], tp=d0['tp'], clean=clean(d0), q=res['spin']))
            print('done', res['file'], flush=True)
    json.dump(dict(rows=rows, spin=spin, errors=err), open(os.path.join(OUT, 'tpx14_rows.json'), 'w'))


def reference_check(R):
    """t' = -0.3 here against the stored ed2d.py rows of the same twists (unbind_rows.json, 4x4 x = 1/4)."""
    p = os.path.join(OUT, 'unbind_rows.json')
    if not os.path.exists(p):
        return ['   (unbind_rows.json missing)']
    old = {(d['tw'], tuple(np.round(d['k'], 3))): d for d in json.load(open(p))['rows']
           if d['geo'] == '4x4' and abs(d['x'] - 0.25) < 1e-6 and 'g2' in d}
    dev = {key: [] for key in ('eq', 'g2', 'ephi', 'T')}
    n = 0
    for d in R:
        if d['tp'] != -0.3:
            continue
        o = old.get((d['tw'], tuple(np.round(d['k'], 3))))
        if o is None:
            continue
        n += 1
        for key in dev:
            if key in d and key in o:
                dev[key].append(abs(d[key] - o[key]))
    return [f'   matched (twist, k) rows: {n}; max |difference|: ' +
            ', '.join(f'{k} {max(v):.1e}' if v else f'{k} -' for k, v in dev.items())]


def report(D):
    rows = [d for d in D['rows'] if 'g2' in d]
    L = [__doc__.strip().splitlines()[0], '']
    L += ['0. Reference: t\' = -0.3 from twist20_sym.py against the stored ed2d.py runs.'] + reference_check(rows)
    L += ['', 'Dropped (tp, tw, gap, multiplet gap): ' + '; '.join(
        str(t) for t in sorted({(d['tp'], d['tw'], round(d['gap'], 4), None if d['mgap'] is None else round(d['mgap'], 4))
                                for d in rows if not clean(d)}))]
    if D['errors']:
        L.append('Errors: ' + '; '.join(f'{a} {b}' for a, b in D['errors']))
    R = [d for d in rows if clean(d)]
    L += ['', 'A. Per t\' (clean twists, all k). Strong phi: g^2 >= 0.70. Strong pole: f1 >= 0.5, |s1| <= 0.6t. AN: antinodal FS k.',
          "   t'    x_vH  side  twists  nk | eq med [min] | strong phi n (AN) max g2 max share | strong pole n (AN) above mu, med s1 |"
          ' AN: n, med eq, med T, med d, frac d<0, med share']
    for tp in TPS:
        S = [d for d in R if d['tp'] == tp]
        if not S:
            continue
        xv = xvh(tp)
        eq = np.array([d['eq'] for d in S])
        st = [d for d in S if d['g2'] >= STRONG]
        P = [d for d in S if d['f1'] >= 0.5 and abs(d['s1']) <= 0.6]
        A = [d for d in S if d.get('an') and 'd' in d]
        m = lambda key, Z: np.median([d[key] for d in Z]) if Z else np.nan
        L.append(f'   {tp:+.1f}  {xv:.3f}  {"past" if 0.25 > xv else "below"}  {len({d["tw"] for d in S}):3d} {len(S):4d} | '
                 f'{np.median(eq):.2f} [{eq.min():.2f}] | {len(st):3d} ({sum(1 for d in st if d.get("an"))}) '
                 f'{max(d["g2"] for d in S):.2f} {max(d["share"] for d in S):.2f} | {len(P):3d} ({sum(1 for d in P if d.get("an"))}) '
                 f'{sum(d["s1"] > 0 for d in P)}, {m("s1", P):+.2f} | {len(A)}, {m("eq", A):.2f}, {m("T", A):.2f}, {m("d", A):+.2f}, '
                 f'{np.mean([d["d"] < 0 for d in A]) if A else np.nan:.2f}, {m("share", A):.2f}')
    L += ['', 'A2. Symmetry copies merged (phi_twist.distinct), per twist: strong / distinct points (AN strong, strong with d < 0).',
          "   t'    distinct  strong (frac)  AN  bound | per twist"]
    for tp in TPS:
        S = [d for d in R if d['tp'] == tp]
        if not S:
            continue
        tot, parts = np.zeros(4, int), []
        for tw in sorted({d['tw'] for d in S}):
            Z = distinct([d for d in S if d['tw'] == tw])
            st = [d for d in Z if d['g2'] >= STRONG]
            c = np.array([len(Z), len(st), sum(1 for d in st if d.get('an')), sum(1 for d in st if d.get('d', 1) < 0)])
            tot += c
            parts.append(f'{tw}: {c[1]}/{c[0]} ({c[2]}, {c[3]})')
        L.append(f'   {tp:+.1f}  {tot[0]:4d}  {tot[1]:3d} ({tot[1] / tot[0]:.2f})  {tot[2]:3d}  {tot[3]:3d} | ' + '; '.join(parts))
    L += ['', 'B. P(strong phi) against eps_q~ - mu, per t\' (clean, all k): n, P(strong), med g2, med share per bin.',
          '   eq bin     | ' + ' | '.join(f"t'={tp:+.1f}" for tp in TPS)]
    for lo, hi in BINS:
        parts = []
        for tp in TPS:
            S = [d for d in R if d['tp'] == tp and lo <= d['eq'] < hi]
            parts.append(f'{len(S):3d} {np.mean([d["g2"] >= STRONG for d in S]):.2f} {np.median([d["g2"] for d in S]):.2f} '
                         f'{np.median([d["share"] for d in S]):.2f}' if S else '  -')
        L.append(f'   [{lo:.1f},{hi:.1f}) | ' + ' | '.join(parts))
    L += ['', 'C. Binding per bin: n, frac d<0, med d of the largest phi (clean, all k with T).',
          '   eq bin     | ' + ' | '.join(f"t'={tp:+.1f}" for tp in TPS)]
    for lo, hi in BINS:
        parts = []
        for tp in TPS:
            S = [d for d in R if d['tp'] == tp and lo <= d['eq'] < hi and 'd' in d]
            parts.append(f'{len(S):3d} {np.mean([d["d"] < 0 for d in S]):.2f} {np.median([d["d"] for d in S]):+.2f}' if S else '  -')
        L.append(f'   [{lo:.1f},{hi:.1f}) | ' + ' | '.join(parts))
    L += ['', 'D. Spin partner, S^+(q), clean twists: near Q (|q-Q| <= 0.3 pi) and at the q that sets T at each AN k.',
          "   t'    twists | near Q: S  w1  f<0.5  coh  wbar | partner q: n  S  w1  f<0.5  coh  wbar  |q-Q|"]
    for tp in TPS:
        Z = [s for s in D['spin'] if s['tp'] == tp and s['clean']]
        if not Z:
            continue
        nq = [r for s in Z for r in s['q'] if qdist(r['q']) <= 0.3 + 1e-9]
        pq = []
        for s in Z:
            byq = {tuple(np.round(r['q'], 4)): r for r in s['q']}
            for d in R:
                if d['file'] == s['file'] and d.get('an') and d.get('tq'):
                    r = byq.get(tuple(np.round(d['tq'], 4)))
                    if r:
                        pq.append(r)
        f = lambda Y, k: np.median([r[k] for r in Y]) if Y else np.nan
        L.append(f'   {tp:+.1f} {len(Z):4d} | {f(nq, "S"):.3f} {f(nq, "w1"):.3f} {f(nq, "flow"):.2f} {f(nq, "coh"):.2f} {f(nq, "wbar"):.2f} | '
                 f'{len(pq):3d} {f(pq, "S"):.3f} {f(pq, "w1"):.3f} {f(pq, "flow"):.2f} {f(pq, "coh"):.2f} {f(pq, "wbar"):.2f} '
                 f'{np.median([qdist(r["q"]) for r in pq]) if pq else np.nan:.2f}')
    L += ['', 'E. Strong phi per t\' (clean): tw, k/pi, AN, xi, eq, g2, share, eps_phi, T, d, f1, s1.']
    for tp in TPS:
        for d in sorted([d for d in R if d['tp'] == tp and d['g2'] >= STRONG], key=lambda d: (d['tw'], d['k'])):
            L.append(f"   {tp:+.1f} {d['tw']} ({d['k'][0]:+.2f},{d['k'][1]:+.2f}) {'*' if d.get('an') else ' '} {d['xi']:+.2f} "
                     f"{d['eq']:.2f} {d['g2']:.2f} {d['share']:.2f} {d['ephi']:.2f} "
                     f"{d.get('T', np.nan):.2f} {d.get('d', np.nan):+.2f} {d['f1']:.2f} {d['s1']:+.2f}")
    return '\n'.join(L)


def figure(D):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    R = [d for d in D['rows'] if 'g2' in d and clean(d)]
    col = {-0.2: '#d95f02', -0.3: '#7570b3', -0.4: '#1b9e77'}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for tp in TPS:
        S = [d for d in R if d['tp'] == tp]
        lab = f"t'={tp:+.1f} (x_vH={xvh(tp):.2f})"
        ax[0].scatter([d['eq'] for d in S], [d['g2'] for d in S], s=12, color=col[tp], alpha=0.7, label=lab)
        ax[1].scatter([d['eq'] for d in S], [d['share'] for d in S], s=12, color=col[tp], alpha=0.7)
        T = [d for d in S if 'd' in d]
        ax[2].scatter([d['eq'] for d in T], [d['d'] for d in T], s=12, color=col[tp], alpha=0.7)
    ax[0].axhline(STRONG, color='k', lw=0.6, ls='--')
    ax[0].set_yscale('log')
    ax[0].set_ylabel(r'$g^2$ of $\varphi$ ($t^2$)')
    ax[1].set_ylabel(r'share of $\varphi$')
    ax[2].axhline(0, color='k', lw=0.6, ls='--')
    ax[2].set_ylabel(r'$d=\epsilon_\varphi-T$ ($t$)')
    for a in ax:
        a.set_xlabel(r'$\epsilon_{\tilde q}-\mu$ ($t$)')
    ax[0].legend(fontsize=7)
    fig.suptitle(r"$4\times4$, $U=8t$, $x=1/4$, clean twists only", fontsize=9)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'fig_tpx14.{ext}'), dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nproc', type=int, default=6)
    p.add_argument('--report', action='store_true')
    A = p.parse_args()
    if not A.report:
        run(A.nproc)
    D = json.load(open(os.path.join(OUT, 'tpx14_rows.json')))
    txt = report(D)
    print(txt)
    open(os.path.join(OUT, 'tpx14.txt'), 'w').write(txt + '\n')
    figure(D)


if __name__ == '__main__':
    main()
