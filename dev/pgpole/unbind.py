"""How phi leaves on doping: unbinding plot and spin-partner test (pgpole_notes.tex, Sec. "How phi leaves").

Question (2026-12-12): at x = 0.3 (past the U = 0 van Hove doping x_vH = 0.274 at t' = -0.3t) the 20-site twists have no strong
phi. Is the loss controlled by the doorway level eps_q~ - mu moving away (detuning), by the Fermi-surface topology (a jump at
x_vH at fixed eps_q~), or by the spin partner losing its coherence?

Part A, unbinding plot. Every t' = -0.3t, U = 8t run at x > 0 (4x4 twisted and periodic/antiperiodic, the second 16-site cluster,
18 and 20 sites, 20-site twists), every k, with the phi of phi_twist.py (largest-residue pole of Sigma_q~ in (0, 1.5t]):
eps_q~ = a_1, g^2, share, eps_phi, and, where spin spectra exist (4x4 twists x = 1/16 ... 3/8, 20-site twists), T and d.
Clean ground states only: Ritz gap >= GAPMIN and no spin multiplet (20-site twists: E(S_z=1) - E0 >= GAPMIN; runs with an
S_z = 1 sibling file in the same folder: sibling E0 - E0 >= GAPMIN). Odd-N runs are the S_z = 1/2 doublet (as phi_twist.py).
Part B, spin partner. Per spin file (clean only) and q != 0, the S^+(q) spectrum: total weight S(q), lowest pole holding >= 5%
(w1), fraction of weight below 0.5t, largest single-pole fraction (coherence), and mean energy; near Q and at the q that sets the
threshold T of each antinodal phi.
  python unbind.py [--nproc 6]     (rows -> results/pgpole/unbind_rows.json, report unbind.txt, figure fig_unbind.{pdf,png})
  python unbind.py --report        (report and figure from the stored rows)
"""
import argparse
import glob
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pg_util import OUT, RES  # noqa: E402
import phi_twist  # noqa: E402

GAPMIN = 0.02
STRONG, WEAK = phi_twist.STRONG, phi_twist.WEAK
XVH = 0.274
TAIL = 'tpm0.3_tAA1_tAB1_tBB1_U8_'
# (G_c folder, spin folder or None, filename endings); 18-site runs: ed2d_sym preferred over ed2d18 (same runs, newer code)
SOURCES = [
    ('ed2d_tw4x4', 'ed2d_spinq_tw4x4', ('_n8_7_s0.npz', '_n7.npz', '_n7_6_s0.npz', '_n6.npz', '_n5.npz')),
    ('ed2d_sym_tw20', 'ed2d_spinq_tw20', ('_n8.npz', '_n7.npz')),
    ('ed2d_sym', None, ('_n6.npz', '_n7.npz', '_n8.npz')),
    ('ed2d18', None, ('_n6.npz', '_n7.npz', '_n8.npz')),
    ('ed2d_scan', None, ('_n5.npz', '_n6.npz', '_n7.npz')),
    ('ed2d_twpole', None, ('_n7.npz',)),
]
GEO = {'L1_4_0_L2_0_4': '4x4', 'L1_4_1_L2_0_4': '16b', 'L1_4_2_L2_m1_4': '18', 'L1_4_2_L2_m2_4': '20'}


def geo(b):
    return next((g for p, g in GEO.items() if b.startswith(p)), '?')


def files():
    out, seen = [], set()
    for gdir, sdir, ends in SOURCES:
        for f in sorted(glob.glob(os.path.join(RES, gdir, f'*{TAIL}*.npz'))):
            b = os.path.basename(f)
            if not any(b.endswith(e) for e in ends):
                continue
            key = b.replace('_s0.npz', '.npz')
            if gdir in ('ed2d_sym', 'ed2d18') and key in seen:
                continue
            seen.add(key)
            out.append((f, sdir))
    return out


def multiplet_gap(f, sdir):
    """E(S_z = 1) - E0 if known (spin file or S_z = 1 sibling file), else None. Odd N: None."""
    b = os.path.basename(f)
    m = re.search(r'_n(\d+)(?:_(\d+))?(_s0)?\.npz$', b)
    nup, ndn = int(m.group(1)), int(m.group(2) or m.group(1))
    if nup != ndn:
        return None
    if sdir and sdir.endswith('ed2d_spinq_tw20'):
        s = np.load(os.path.join(RES, sdir, b))
        return float(s['E_sz1'][0]) - float(s['E0'])
    sib = f.replace(f'_n{nup}.npz', f'_n{nup + 1}_{ndn - 1}.npz')
    if os.path.exists(sib):
        return float(np.load(sib)['E0']) - float(np.load(f)['E0'])
    return None


def work(arg):
    f, sdir = arg
    phi_twist.SPIN_DIR = os.path.join(RES, sdir) if sdir else os.path.join(RES, '_none_')
    b = os.path.basename(f)
    try:
        res = phi_twist.analyze(f)
    except Exception as e:  # noqa: BLE001
        return dict(file=b, error=repr(e))
    if 'timeout' in res:
        return dict(file=b, error='timeout')
    mg = multiplet_gap(f, sdir)
    for d in res['rows']:
        d.update(file=b, geo=geo(b), mgap=mg)
    spin = spin_stats(os.path.join(RES, sdir, b.replace('_s0.npz', '.npz'))) if sdir else None
    return dict(file=b, rows=res['rows'], spin=spin)


def spin_stats(sf):
    if not os.path.exists(sf):
        return None
    s = np.load(sf)
    E0, qg = float(s['E0']), s['pgrid']
    out = []
    for iq in range(1, len(qg)):
        ch = [t for t in ('cos', 'sin', 'exp') if f'BP_Sp_{iq}_{t}' in s.files]  # exp: complex twist; cos, sin: real twist
        if not ch:
            continue
        P = np.concatenate([s[f'BP_Sp_{iq}_{t}'] - E0 for t in ch])
        W = np.concatenate([s[f'BW_Sp_{iq}_{t}'] for t in ch])
        m = P > 1e-6
        P, W = P[m], W[m]
        if W.sum() <= 0:
            continue
        o = np.argsort(P)
        P, W = P[o], W[o]
        m5 = W >= 0.05 * W.sum()
        w1 = P[m5][0] if m5.any() else np.nan   # no single pole with 5% (many-pole real-twist spectra)
        out.append(dict(q=(np.mod(qg[iq] / np.pi + 1, 2) - 1).tolist(), S=float(W.sum()), w1=float(w1),
                        flow=float(W[P < 0.5].sum() / W.sum()), coh=float(W.max() / W.sum()), wbar=float(P @ W / W.sum())))
    return out


def clean(d):
    return d['gap'] >= GAPMIN and (d['mgap'] is None or d['mgap'] >= GAPMIN) and not phi_twist.multiplet(d)


def qdist(q, Q=(1.0, 1.0)):
    dq = np.abs(np.mod(np.array(q) - np.array(Q) + 1, 2) - 1)
    return float(np.hypot(*dq))


def report(D):
    rows = [d for d in D['rows'] if 'g2' in d]
    L = [__doc__.strip().splitlines()[0], '']
    nfile = len({d['file'] for d in D['rows']})
    ncl = len({d['file'] for d in rows if clean(d)})
    L.append(f'{nfile} runs with rows, {ncl} clean (Ritz gap >= {GAPMIN}t; multiplets dropped where a multiplet gap or q = 0 S+ weight exists); errors: {len(D["errors"])}')
    dropped = sorted({(d['geo'], round(d['x'], 4), d['tw'], round(d['gap'], 4), None if d['mgap'] is None else round(d['mgap'], 4),
                       None if d.get('S') is None else round(d['S'], 2)) for d in D['rows'] if not clean(d)})
    L.append('dropped (geo, x, tw, gap, multiplet gap, S from the q = 0 S+ weight): ' + '; '.join(str(t) for t in dropped))
    unchk = sorted({(d['geo'], round(d['x'], 4), d['tw']) for d in rows if clean(d) and d.get('S') is None and d['mgap'] is None})
    L.append(f'kept but not checked for a multiplet (no spin file, no multiplet gap): {len(unchk)} runs: '
             + '; '.join(str(t) for t in unchk))
    R = [d for d in rows if clean(d)]
    L += ['', 'A1. Per doping (clean runs, all k): eps_q~ - mu, phi; strong g^2 >= 0.70. AN: antinodal Fermi-surface k.',
          '   x      geo   runs   nk | eq med [min] | frac eq<4.6 | n strong (AN) | max g2 | max share | AN: med eq, med eps_phi, med T, med d']
    for x in sorted({round(d['x'], 4) for d in R}):
        for g in sorted({d['geo'] for d in R if round(d['x'], 4) == x}):
            S = [d for d in R if round(d['x'], 4) == x and d['geo'] == g]
            eq = np.array([d['eq'] for d in S])
            st = [d for d in S if d['g2'] >= STRONG]
            A = [d for d in S if d.get('an')]
            med = lambda key, Z: (f'{np.median([d[key] for d in Z if key in d]):+.2f}' if any(key in d for d in Z) else '  -  ')
            L.append(f'   {x:.4f} {g:<4} {len({d["file"] for d in S}):4d} {len(S):4d} | {np.median(eq):.2f} [{eq.min():.2f}] | '
                     f'{np.mean(eq < 4.6):.2f} | {len(st):2d} ({sum(1 for d in st if d.get("an"))}) | '
                     f'{max(d["g2"] for d in S):.2f} | {max(d["share"] for d in S):.2f} | '
                     f'{med("eq", A)} {med("ephi", A)} {med("T", A)} {med("d", A)} (n={len(A)})')
    L += ['', 'A2. Strong-phi probability against eps_q~ - mu, below and above x_vH = 0.274 (clean runs, all k, all geometries).',
          '   At fixed eps_q~ a detuning picture gives the same probability on both sides; a topology picture gives a drop above x_vH.',
          '   eq bin      | x < x_vH: n, P(strong), med g2, med share | x > x_vH: n, P(strong), med g2, med share']
    bins = [(2.5, 4.0), (4.0, 4.6), (4.6, 5.2), (5.2, 5.8), (5.8, 6.5), (6.5, 9.0)]
    for lo, hi in bins:
        parts = []
        for side in (lambda x: x < XVH, lambda x: x > XVH):
            S = [d for d in R if side(d['x']) and lo <= d['eq'] < hi]
            if S:
                parts.append(f'{len(S):4d} {np.mean([d["g2"] >= STRONG for d in S]):.2f} {np.median([d["g2"] for d in S]):.2f} '
                             f'{np.median([d["share"] for d in S]):.2f}')
            else:
                parts.append('   -')
        L.append(f'   [{lo:.1f},{hi:.1f}) | ' + ' | '.join(parts))
    L += ['', 'A3. Rank correlations over clean k-points at x < x_vH (Spearman): g2 against eq, against xi_k (free band), and',
          '   logistic-free check: within each eq bin, median x of the strong points against all points.']
    from scipy.stats import spearmanr
    S = [d for d in R if d['x'] < XVH]
    L.append(f'   rho(g2, eq) = {spearmanr([d["g2"] for d in S], [d["eq"] for d in S])[0]:+.2f}; '
             f'rho(g2, |xi|) = {spearmanr([d["g2"] for d in S], [abs(d["xi"]) for d in S])[0]:+.2f}; '
             f'rho(g2, x) = {spearmanr([d["g2"] for d in S], [d["x"] for d in S])[0]:+.2f}; '
             f'rho(eq, x) = {spearmanr([d["eq"] for d in S], [d["x"] for d in S])[0]:+.2f}')
    L += ['', 'A4. Binding of the largest phi against eps_q~ - mu (spin sets, clean): median d and frac d<0 per eq bin and side.',
          '   eq bin      | x < x_vH: n, frac d<0, med d | x > x_vH: n, frac d<0, med d']
    for lo, hi in bins:
        parts = []
        for side in (lambda x: x < XVH, lambda x: x > XVH):
            S = [d for d in R if side(d['x']) and lo <= d['eq'] < hi and 'd' in d]
            parts.append(f'{len(S):4d} {np.mean([d["d"] < 0 for d in S]):.2f} {np.median([d["d"] for d in S]):+.2f}' if S else '   -')
        L.append(f'   [{lo:.1f},{hi:.1f}) | ' + ' | '.join(parts))
    L += ['', 'B. Spin partner, S^+(q) of clean spin runs. Near Q: q within 0.3 pi of (pi, pi). Partner q: the q that sets T at each',
          '   antinodal k (all AN k, not only strong). Columns: median over twists of S(q), w1, frac below 0.5t, coherence, mean energy.',
          '   geo  x      runs | near Q: S  w1  f<0.5  coh  wbar | partner q: n  S  w1  f<0.5  coh  wbar  |q-Q|']
    SP = D['spin']
    for x in sorted({round(s['x'], 4) for s in SP}):
        for g in sorted({s['geo'] for s in SP if round(s['x'], 4) == x}):
            Z = [s for s in SP if round(s['x'], 4) == x and s['geo'] == g and s['clean']]
            if not Z:
                continue
            nq = [r for s in Z for r in s['q'] if qdist(r['q']) <= 0.3 + 1e-9]
            pq = []
            for s in Z:
                byq = {tuple(np.round(r['q'], 4)): r for r in s['q']}
                for qq in s['partner_q']:
                    r = byq.get(tuple(np.round(qq, 4)))
                    if r:
                        pq.append(r)
            f = lambda Y, k: np.nanmedian([r[k] for r in Y]) if Y else np.nan
            L.append(f'   {g:<4} {x:.4f} {len(Z):4d} | {f(nq, "S"):.3f} {f(nq, "w1"):.3f} {f(nq, "flow"):.2f} {f(nq, "coh"):.2f} '
                     f'{f(nq, "wbar"):.2f} | {len(pq):3d} {f(pq, "S"):.3f} {f(pq, "w1"):.3f} {f(pq, "flow"):.2f} {f(pq, "coh"):.2f} '
                     f'{f(pq, "wbar"):.2f} {np.median([qdist(r["q"]) for r in pq]) if pq else np.nan:.2f}')
    return '\n'.join(L)


def figure(D):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    R = [d for d in D['rows'] if 'g2' in d and clean(d)]
    xs = sorted({round(d['x'], 4) for d in R})
    cmap = plt.get_cmap('viridis')
    col = {x: cmap(0.9 * (x - min(xs)) / (max(xs) - min(xs))) for x in xs}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for x in xs:
        S = [d for d in R if round(d['x'], 4) == x]
        mk = 'o' if x < XVH else '^'
        ax[0].scatter([d['eq'] for d in S], [d['g2'] for d in S], s=10, color=col[x], marker=mk, label=f'{x:.3f}', alpha=0.7)
        ax[1].scatter([d['eq'] for d in S], [d['share'] for d in S], s=10, color=col[x], marker=mk, alpha=0.7)
        T = [d for d in S if 'd' in d]
        if T:
            ax[2].scatter([d['eq'] for d in T], [d['d'] for d in T], s=10, color=col[x], marker=mk, alpha=0.7)
    ax[0].axhline(STRONG, color='k', lw=0.6, ls='--')
    ax[0].set_yscale('log')
    ax[0].set_ylabel(r'$g^2$ of $\varphi$ ($t^2$)')
    ax[1].set_ylabel(r'share of $\varphi$')
    ax[2].axhline(0, color='k', lw=0.6, ls='--')
    ax[2].set_ylabel(r'$d=\epsilon_\varphi-T$ ($t$)')
    for a in ax:
        a.set_xlabel(r'$\epsilon_{\tilde q}-\mu$ ($t$)')
    ax[0].legend(title='x (triangles: x > x$_{vH}$)', fontsize=7, title_fontsize=7, ncol=2)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'fig_unbind.{ext}'), dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nproc', type=int, default=6)
    p.add_argument('--report', action='store_true')
    p.add_argument('--tlim', type=int, default=phi_twist.TLIM, help='time limit per run (s)')
    A = p.parse_args()
    phi_twist.TLIM = A.tlim
    path = os.path.join(OUT, 'unbind_rows.json')
    if not A.report:
        F = files()
        print(len(F), 'runs', flush=True)
        rows, spin, err = [], [], []
        with Pool(A.nproc) as pool:
            for res in pool.imap_unordered(work, F):
                if 'error' in res:
                    err.append([res['file'], res['error']])
                    print('ERROR', res['file'], res['error'], flush=True)
                    continue
                rows += res['rows']
                if res['spin'] is not None and res['rows']:
                    d0 = res['rows'][0]
                    spin.append(dict(file=res['file'], geo=d0['geo'], x=d0['x'], clean=clean(d0), q=res['spin']))
                print('done', res['file'], len(rows), flush=True)
        json.dump(dict(rows=rows, spin=spin, errors=err), open(path, 'w'))
    D = json.load(open(path))
    for s in D['spin']:
        s['partner_q'] = [d['tq'] for d in D['rows'] if d['file'] == s['file'] and d.get('an') and d.get('tq')]
    txt = report(D)
    print(txt)
    open(os.path.join(OUT, 'unbind.txt'), 'w').write(txt + '\n')
    figure(D)


if __name__ == '__main__':
    main()
