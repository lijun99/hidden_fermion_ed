"""Cheap checks requested by the external review (2026-12-08), all on existing spectra.

(1) Mott pole versus U: sheared 16-site cluster, x = 0, t' = 0, U = 4, 6, 8, 10, 12t. Per k the dominant low-energy pole of Sigma_c
    (largest c_j = R_j/(s_j^2 + w0^2), w0 = 0.3t): its q~ content R_1/V^2, its share f_1 and its position s_1; hottest k and
    medians over k. In the atomic limit the pole is q~ itself (R_1/V^2 = 1).
(2) Lanczos depth: each side's 200-step tridiagonal matrix is rebuilt from its Ritz poles and truncated to n = 5 ... 150 steps,
    which is exactly what an n-step run would give. Reported at representative momenta: s_1, R_1, f_1 and lam_c, and the pole of
    Sigma_q~ nearest the doped antinodal partner.
(3) Three-level model at the doped antinode: Sigma_q~ replaced by its pole nearest +0.54t (eps_chi, g^2), the 2x2 problem
    (eps_q~, eps_chi, g) solved for the lower pole s_- and its q~ weight; "dressed" adds the rest of Re Sigma_q~ as a static
    shift of eps_q~, evaluated at mu (w = 0, no input from the exact pole) and, for reference, at the exact s_1.
(4) Truncated Krylov chain: G_c with Sigma^(n) set to zero (static truncation at level n = 2..6; n = 2 is the static {e,d} =
    two-pole level) against the exact G_c on the imaginary axis, relative L2 over k and w in [0.05, 1]t (low) and [0.05, 20]t
    (full), for the runs of the closure figure with U >= 8t.
  python dev/review_checks.py [--out results/review_checks.txt] [--parts 1234]
"""
import argparse
import glob
import os
import sys

import numpy as np

_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
from analyze_cf import lanczos_measure  # noqa: E402
from analyze_compress_nb import merge_spin0, poles  # noqa: E402
from analyze_sigpole import sigma_poles  # noqa: E402
from make_figs import _style  # noqa: E402

W0 = 0.3


def kpi(r, ik):
    return np.mod(r['ks'][ik] / np.pi + 1, 2) - 1


def find_k(r, target):
    for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
        if np.allclose(np.abs(kpi(r, ik)), np.abs(target), atol=0.02):
            return ik
    raise ValueError(f'momentum {target} not found')


def dominant(P, W, w0=W0):
    s, R = sigma_poles(P, W)
    c = R / (s ** 2 + w0 ** 2)
    j = int(np.argmax(c))
    return dict(s1=s[j], R1=R[j], f1=c[j] / c.sum(), lam=c.sum())


def cf(P, W):
    a, b = lanczos_measure(P, W)
    return a, b


def side_poles(r, ik, side):
    E0, mu = float(r['E0']), float(r['mu'])
    sgn = -1 if side == 'm' else 1
    P, W = [], []
    for t in ('cos', 'sin', 'exp'):
        key = f'P_{side}_{ik}_c_{t}'
        if key in r:
            P.append(sgn * (r[key] - E0) - mu)
            W.append(r[f'W_{side}_{ik}_c_{t}'])
    return np.concatenate(P), np.concatenate(W)


def truncate(P, W, n):
    """Ritz poles and weights of an n-step Lanczos run with the same starting vector."""
    tot = W.sum()
    a, b = lanczos_measure(P, W)
    n = min(n, len(a))
    T = np.diag(a[:n]) + np.diag(b[:n - 1], 1) + np.diag(b[:n - 1], -1)
    e, v = np.linalg.eigh(T)
    return e, tot * v[0] ** 2


def sigq_poles(P, W):
    """Poles and residues of Sigma_q~ = b_1^2 G^(2): Jacobi matrix from level 2 on."""
    a, b = cf(P, W)
    n = min(len(a) - 2, len(b) - 1)
    T = np.diag(a[2:n + 2]) + np.diag(b[2:n + 1], 1) + np.diag(b[2:n + 1], -1)
    e, v = np.linalg.eigh(T)
    return e, b[1] ** 2 * v[0] ** 2, a, b


def cf_trunc(a, b, z, n):
    """G_c with Sigma^(n) = 0: continued fraction of levels 0..n-1."""
    g = 1.0 / (z - a[n - 1])
    for m in range(n - 2, -1, -1):
        g = 1.0 / (z - a[m] - b[m] ** 2 * g)
    return g


def cf_full(a, b, z):
    return cf_trunc(a, b, z, len(a))


def part1(L):
    L.append('(1) Mott pole versus U, sheared 16-site cluster, x = 0, t\' = 0 (dominant pole per k, w0 = 0.3t)')
    for U in (4, 6, 8, 10, 12):  # U = 6, 10t: added 2026-12-08 (jobs/jobs_scan.txt)
        fn = f'results/ed2d_scan/L1_4_1_L2_0_4_bc+1+1_tAA1_tAB1_tBB1_U{U}_n8.npz'
        if not os.path.exists(fn):
            fn = fn.replace('ed2d_scan', 'ed2d_sf')
        if not os.path.exists(fn):
            L.append(f'  U={U:2d}: missing')
            continue
        r = merge_spin0(fn)
        rows = []
        for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
            P, W = poles(r, ik, 'c')
            W = W / W.sum()
            a, b = cf(P, W)
            d = dominant(P, W)
            d['V2'] = b[0] ** 2
            d['k'] = kpi(r, ik)
            rows.append(d)
        h = max(rows, key=lambda d: d['lam'])
        L.append(f'  U={U:2d}: V^2={rows[0]["V2"]:.2f} (U^2/4={U * U / 4:.0f}); hottest k ({h["k"][0]:+.2f},{h["k"][1]:+.2f}) '
                 f'lam_c {h["lam"]:.2f} f1 {h["f1"]:.2f} s1 {h["s1"]:+.3f} R1/V^2 {h["R1"] / h["V2"]:.2f}; '
                 f'medians over k: R1/V^2 {np.median([d["R1"] / d["V2"] for d in rows]):.2f}, '
                 f'f1 {np.median([d["f1"] for d in rows]):.2f}, range R1/V^2 {min(d["R1"] / d["V2"] for d in rows):.2f}-'
                 f'{max(d["R1"] / d["V2"] for d in rows):.2f}')
    L.append('')


CASES = [  # label, file, momentum (units of pi), Sigma_q~ partner target (or None)
    ('4x4 tw(1/3,1/3) x=1/8 tp=-0.3 antinode', 'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw0.3333_0.3333_tpm0.3_tAA1_tAB1_tBB1_U8_n7.npz',
     (1 / 12, 11 / 12), 0.54),
    ('18-site (+,-) x=1/9 tp=0 (1,0)', 'results/ed2d18/L1_4_2_L2_m1_4_bc+1m1_tAA1_tAB1_tBB1_U8_n8.npz', (1.0, 0.0), 0.55),
    ('4x4 periodic x=0 tp=-0.3 hottest', 'results/ed2d_scan/L1_4_0_L2_0_4_bc+1m1_tpm0.3_tAA1_tAB1_tBB1_U8_n8.npz', None, None),
    ('18-site (+,-) x=0 tp=0 (1,0)', 'results/ed2d18/L1_4_2_L2_m1_4_bc+1m1_tAA1_tAB1_tBB1_U8_n9.npz', (1.0, 0.0), None),
]


def case_k(r, k):
    if k is not None:
        return find_k(r, k)
    best, ikb = -1, None
    for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
        P, W = poles(r, ik, 'c')
        lam = dominant(P, W / W.sum())['lam']
        if lam > best:
            best, ikb = lam, ik
    return ikb


def part2(L):
    L.append('(2) Lanczos depth: each side truncated to n steps (200 = the run)')
    for lab, fn, k, tgt in CASES:
        r = merge_spin0(fn)
        ik = case_k(r, k)
        L.append(f'  {lab}, k=({kpi(r, ik)[0]:+.2f},{kpi(r, ik)[1]:+.2f})')
        for n in (5, 10, 15, 20, 50, 100, 150, 200):
            Ps, Ws = [], []
            for side in ('m', 'p'):
                p, w = side_poles(r, ik, side)
                p, w = truncate(p, w, n)
                Ps.append(p)
                Ws.append(w)
            P, W = np.concatenate(Ps), np.concatenate(Ws)
            W = W / W.sum()
            d = dominant(P, W)
            a, b = cf(P, W)
            line = (f'    n={n:3d}: s1 {d["s1"]:+.4f}  R1 {d["R1"]:.4f}  R1/V^2 {d["R1"] / b[0] ** 2:.4f}  f1 {d["f1"]:.3f}  '
                    f'lam_c {d["lam"]:.3f}  eps_q~ {a[1]:+.3f}')
            if tgt is not None:
                e, R, _, _ = sigq_poles(P, W)
                m = (e > 0) & (e < 1.5)
                j = np.where(m)[0][np.argmax(R[m])]
                line += f'  Sigma_q~ strongest pole in (0,1.5t): {e[j]:+.4f} (residue {R[j]:.3f})'
            L.append(line)
    L.append('')


def part3(L):
    L.append('(3) Three-level model at the doped antinode')
    for lab, fn, k, tgt in CASES[:2]:
        r = merge_spin0(fn)
        ik = find_k(r, k)
        P, W = poles(r, ik, 'c')
        W = W / W.sum()
        d = dominant(P, W)
        e, R, a, b = sigq_poles(P, W)
        V2, eq = b[0] ** 2, a[1]
        m = (e > 0) & (e < 1.5)
        j = np.where(m)[0][np.argmax(R[m])]
        ex, g2 = e[j], R[j]
        H = np.array([[eq, np.sqrt(g2)], [np.sqrt(g2), ex]])
        ev, vv = np.linalg.eigh(H)
        Rr, er = np.delete(R, j), np.delete(e, j)
        rest0, rest = np.sum(Rr / (0.0 - er)), np.sum(Rr / (d['s1'] - er))
        ev0, vv0 = np.linalg.eigh(np.array([[eq + rest0, np.sqrt(g2)], [np.sqrt(g2), ex]]))
        evd, vvd = np.linalg.eigh(np.array([[eq + rest, np.sqrt(g2)], [np.sqrt(g2), ex]]))
        L.append(f'  {lab}: exact s1 {d["s1"]:+.3f}, R1/V^2 {d["R1"] / V2:.3f} (V^2 {V2:.2f}); eps_q~ {eq:+.3f}; '
                 f'Sigma_q~ pole eps_chi {ex:+.3f}, g^2 {g2:.3f} (g {np.sqrt(g2):.3f}), share of Sigma_q~ weight in (0,1.5t) '
                 f'{g2 / R[m].sum():.2f}')
        L.append(f'     bare three-level: s_- {ev[0]:+.3f}, q~ weight {vv[0, 0] ** 2:.3f};  dressed at mu (Re rest of Sigma_q~ = '
                 f'{rest0:+.3f}): s_- {ev0[0]:+.3f}, q~ weight {vv0[0, 0] ** 2:.3f};  dressed at s1 ({rest:+.3f}): '
                 f's_- {evd[0]:+.3f}, q~ weight {vvd[0, 0] ** 2:.3f}')
    L.append('')


def part4(L):
    L.append('(4) Static truncation of the Krylov chain: relative L2 error of G_c over k, w in [0.05,1]t (low) and [0.05,20]t (full)')
    files = sorted(glob.glob('results/ed2d_scan/*.npz')) + sorted(glob.glob('results/ed2d18/*.npz')) \
        + sorted(glob.glob('results/ed2d_sf/*.npz'))
    zlo, zfu = 1j * np.geomspace(0.05, 1.0, 40), 1j * np.geomspace(0.05, 20.0, 80)
    NS = (2, 3, 4, 5, 6)
    res = []
    for fn in files:
        r = merge_spin0(fn)
        if r is None or not any(f'P_m_0_c_{t}' in r for t in ('cos', 'sin', 'exp')):
            continue
        p = dict(x=1 - float(r['n']), U=float(r['U']), tp=float(r.get('tp', 0.0)))
        if not _style(p) or p['x'] > 0.39 or p['U'] < 8:
            continue
        num = {(z, n): 0.0 for z in ('lo', 'fu') for n in NS}
        den = {'lo': 0.0, 'fu': 0.0}
        for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
            P, W = poles(r, ik, 'c')
            W = W / W.sum()
            a, b = cf(P, W)
            for zk, z in (('lo', zlo), ('fu', zfu)):
                G = (W[None, :] / (z[:, None] - P[None, :])).sum(1)
                den[zk] += np.sum(np.abs(G) ** 2)
                for n in NS:
                    num[(zk, n)] += np.sum(np.abs(cf_trunc(a, b, z, n) - G) ** 2)
        p['err'] = {key: np.sqrt(v / den[key[0]]) for key, v in num.items()}
        p['run'] = os.path.basename(fn)
        res.append(p)
    L.append(f'  {"group":10s} {"runs":>4s} ' + ' '.join(f'{"lo n=" + str(n):>11s}' for n in NS) + '  '
             + ' '.join(f'{"full n=" + str(n):>11s}' for n in NS))
    for lab, sel in (('x=0', lambda p: p['x'] < 1e-6), ('x=1/16', lambda p: abs(p['x'] - 1 / 16) < 1e-6),
                     ('x>=1/9', lambda p: p['x'] > 0.1)):
        g = [p for p in res if sel(p)]
        f = lambda key: f'{min(p["err"][key] for p in g):.2f}-{max(p["err"][key] for p in g):.2f}'
        L.append(f'  {lab:10s} {len(g):4d} ' + ' '.join(f'{f(("lo", n)):>11s}' for n in NS) + '  '
                 + ' '.join(f'{f(("fu", n)):>11s}' for n in NS))
    L.append('  per run (low-frequency error, n = 2..6):')
    for p in sorted(res, key=lambda p: (p['x'], p['U'], p['tp'])):
        L.append(f'    {p["x"]:.4f} U{p["U"]:g} tp{p["tp"]:+.1f} ' + ' '.join(f'{p["err"][("lo", n)]:.2f}' for n in NS)
                 + f'  {p["run"]}')
    L.append('')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/review_checks.txt')
    ap.add_argument('--parts', default='1234', help='subset of parts to run, e.g. 123')
    a = ap.parse_args()
    L = [__doc__.strip().splitlines()[0], '']
    for i, part in enumerate((part1, part2, part3, part4), 1):
        if str(i) not in a.parts:
            continue
        i0 = len(L)
        part(L)
        print('\n'.join(L[i0:]), flush=True)
    with open(a.out, 'w') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
