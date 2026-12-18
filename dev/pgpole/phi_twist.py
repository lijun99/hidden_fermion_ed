"""Twist test: is phi a bound state (smooth band in k, below the electron + spin-excitation levels) or a discretized member of
that continuum (jumps between levels from twist to twist, sits on a level)? Notes: pgpole_notes.tex, Sec. "What binds phi".

Twisted 4x4, t' = -0.3t: every twist of every (U, x) set in results/ed2d_tw4x4 (x = 1/8: 3x3 grid, three inequivalent twists;
x = 3/16, 1/4 at U = 8, 12, 16: nine irregular twists), every k. Per (twist, k):
  phi       the largest-residue pole of Sigma_q~ in (0, 1.5t] (as phi_scale / the paper's threshold paragraph): eps_phi, g^2,
            and its share of the Sigma_q~ addition weight in (0, 1.5t];
  eq        eps_q~ = a_1 (equal time; the baseline for twist-to-twist noise), mu, the strongest Sigma_c pole (s1, f1);
  levels    if spin spectra exist (results/ed2d_spinq_tw4x4): the two-particle levels E_add,i(k - q) + w_s,j(q), q != 0, with the
            three lowest addition poles of G_c at k - q and the three lowest spin excitations at q holding >= 5% of their weight;
            T = the lowest such level with i = j = 1 (= phi_scale's threshold); d = eps_phi - T; dlev = distance from eps_phi to the
            nearest level, and its null dnull (median over 200 random energies in [eps_phi - 0.3, eps_phi + 0.3]).
Analysis per (U, x), distinct points (one per orbit of the lattice symmetries of the twist and ground state; see distinct()):
  A  per-twist anisotropy of eps_q~(k) (the twists are differently anisotropic finite systems, not samples of one band, so a
     pooled-band smoothness test is not possible on 4x4; found 2026-12-11);
  B  each phi against the levels of its own twist: d, dlev/dnull, dlev1/dnull1 (lowest level per q only), share;
  C  across twists, does phi track its own continuum edge: pairs within 0.2 pi, |Delta eps_phi| against |Delta (eps_phi - T)|;
  D  list of the strong points. Strong: g^2 >= 0.70 (the paper's g^2 >= 0.7t^2); weak: g^2 <= 0.4.
  python phi_twist.py [--nproc 6]        (writes results/pgpole/phi_twist_rows.json and phi_twist.txt)
  python phi_twist.py --report           (rebuild the report from the rows)
  python phi_twist.py --set tw20 [--res DIR]   (20-site twists from twist20_sym.py: phi_twist20_rows.json, phi_twist20.txt)
"""
import argparse
import glob
import json
import os
import signal
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pg_util import OUT, RES  # noqa: E402
from analyze_cf import lanczos_measure  # noqa: E402
from analyze_compress_nb import merge_spin0, poles  # noqa: E402
from analyze_sigpole import sigma_poles  # noqa: E402
from hubbard_levels import sigq_poles, W0  # noqa: E402
from phi_scale import mu0  # noqa: E402

FR = 0.05
NLEV = 3
TLIM = 400
STRONG, WEAK = 0.70, 0.4
SETS = {  # name: (G_c folder, spin folder, file filter, output tag)
    'tw4x4': ('ed2d_tw4x4', 'ed2d_spinq_tw4x4', ('_n7.npz', '_n7_6_s0.npz', '_n6.npz'), 'phi_twist'),
    'tw20': ('ed2d_sym_tw20', 'ed2d_spinq_tw20', ('_n6.npz', '_n7.npz', '_n8.npz'), 'phi_twist20'),
}
SPIN_DIR = os.path.join(RES, 'ed2d_spinq_tw4x4')


def lowest(P, W, n=NLEV, fr=FR):
    if len(P) == 0:
        return []
    o = np.argsort(P)
    P, W = P[o], W[o]
    return P[W >= fr * W.sum()][:n].tolist()


def kindex(ks, kv):
    d = np.abs(np.angle(np.exp(1j * (ks - kv))))
    j = np.where(d.sum(1) < 1e-6)[0]
    return int(j[0]) if len(j) else None


def spin_poles(s, iq, E0):
    """Sz, S+ and S- poles at grid point iq, all stored channels: exp for complex twists, cos and sin for real ones."""
    ch = [(o, t) for o in ('Sz', 'Sp', 'Sm') for t in ('cos', 'sin', 'exp') if f'BP_{o}_{iq}_{t}' in s.files]
    if not ch:
        return np.array([]), np.array([])
    return (np.concatenate([s[f'BP_{o}_{iq}_{t}'] - E0 for o, t in ch]),
            np.concatenate([s[f'BW_{o}_{iq}_{t}'] for o, t in ch]))


def ground_spin(sf):
    """Ground-state spin S from the q = 0 S+ weight of a spin file: N W = S(S+1) - M(M+1), M = (N_up - N_dn)/2.
    The runs keep one member of a multiplet (S > 1/2), not the multiplet average."""
    s = np.load(sf)
    iq0 = [i for i, q in enumerate(s['pgrid']) if np.allclose(np.mod(q + np.pi, 2 * np.pi) - np.pi, 0)]
    if not iq0:
        return None
    W = sum(float(s[f'BW_Sp_{iq0[0]}_{t}'].sum()) for t in ('cos', 'sin', 'exp') if f'BW_Sp_{iq0[0]}_{t}' in s.files)
    M = (int(s['nup']) - int(s['ndn'])) / 2
    SS = int(s['N']) * W + M * (M + 1)
    return float((np.sqrt(1 + 4 * SS) - 1) / 2)


def multiplet(d):
    """Row from a run whose ground state is a spin multiplet beyond the averaged doublet (S > 1/2). S is None without a
    spin file: such rows are kept but unchecked, and the reports list them."""
    return (d.get('S') or 0.0) > 0.6


def spin_levels(sf):
    s = np.load(sf)
    E0, qg = float(s['E0']), s['pgrid']
    lev = {}
    for iq in range(1, len(qg)):
        P, W = spin_poles(s, iq, E0)
        m = P > 1e-6
        lev[iq] = lowest(P[m], W[m]) if m.any() else []
    return qg, lev


def spin_file(ef):
    b = os.path.basename(ef).replace('_s0.npz', '.npz')
    sf = os.path.join(SPIN_DIR, b)
    return sf if os.path.exists(sf) else None


def analyze(ef):
    def alarm(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(TLIM)
    try:
        return _analyze(ef)
    except TimeoutError:
        return {'timeout': os.path.basename(ef)}
    finally:
        signal.alarm(0)


def _analyze(ef):
    b = os.path.basename(ef)
    U = float(b.split('_U')[1].split('_')[0])
    tw = b.split('_tw')[1][:13] if '_tw' in b else 'bc' + b.split('_bc')[1][:6]   # bc runs: unbind.py
    r = merge_spin0(ef)
    ks = r['ks']
    iks = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
    sf = spin_file(ef)
    qg, slev = spin_levels(sf) if sf else (None, None)
    Sg = ground_spin(sf) if sf else None
    add = {}
    for ik in iks:
        P, W = poles(r, ik, 'c')
        m = P > 0
        add[ik] = lowest(P[m], W[m])
    x, m0 = 1 - float(r['n']), mu0(float(r['n']), tp=float(r['tp']))   # free-band mu at the run's own t'
    out = []
    for ik in iks:
        P, W = poles(r, ik, 'c')
        W = W / W.sum()
        a, bb = lanczos_measure(P, W)
        if len(bb) < 3:
            continue
        e, Rq = sigq_poles(a, bb)
        s, R = sigma_poles(P, W)
        c = R / (s ** 2 + W0 ** 2)
        j = int(np.argmax(c))
        up = (e > 0) & (e <= 1.5)
        kk = np.mod(ks[ik] + np.pi, 2 * np.pi) - np.pi
        kf = np.abs(kk)
        an = bool(abs(float(r['eps'][ik]) - m0) < 0.5 and np.degrees(np.arctan2(min(kf), max(kf))) < 20)
        d = dict(U=U, tw=tw, x=round(x, 4), k=(kk / np.pi).round(4).tolist(), gap=float(r['ritz_gap']), eq=float(a[1]), an=an, S=Sg,
                 xi=float(r['eps'][ik]) - m0,
                 f1=float(c[j] / c.sum()), s1=float(s[j]), Wup=float(Rq[up].sum()) if up.any() else 0.0)
        if up.any():
            jj = np.where(up)[0][np.argmax(Rq[up])]
            d.update(ephi=float(e[jj]), g2=float(Rq[jj]), share=float(Rq[jj] / Rq[up].sum()))
            if slev is not None:
                L, L1, T, tq = [], [], np.inf, None
                for iq in range(1, len(qg)):
                    j2 = kindex(ks, ks[ik] - qg[iq])
                    if j2 is None or not add.get(j2) or not slev[iq]:
                        continue
                    if add[j2][0] + slev[iq][0] < T:
                        T, tq = add[j2][0] + slev[iq][0], (np.mod(qg[iq] / np.pi + 1, 2) - 1).round(4).tolist()
                    L += [ea + ws for ea in add[j2] for ws in slev[iq]]
                    L1.append(add[j2][0] + slev[iq][0])
                if L:
                    L, L1 = np.array(L), np.array(L1)
                    rng = np.random.default_rng(ik)
                    ez = d['ephi'] + rng.uniform(-0.3, 0.3, 200)
                    near = lambda lv: float(np.min(np.abs(lv - d['ephi'])))
                    null = lambda lv: float(np.median(np.min(np.abs(lv[None, :] - ez[:, None]), axis=1)))
                    d.update(T=float(T), tq=tq, d=float(d['ephi'] - T), dlev=near(L), dnull=null(L), dlev1=near(L1), dnull1=null(L1))
        out.append(d)
    return {'rows': out}


def wedge(k):
    a = sorted(np.abs(np.asarray(k, float)))[::-1]
    return np.array(a) * np.pi


EQTOL = 1e-6
_D4 = ((1, 0, 0, 1), (-1, 0, 0, 1), (1, 0, 0, -1), (-1, 0, 0, -1), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, -1, 0), (0, -1, -1, 0))


def _kkey(k):
    """k/pi reduced to [-1, 1) and rounded (grid points are >= pi/12 apart)."""
    return tuple(round(float((c + 1) % 2 - 1), 3) for c in k)


def _gk(g, k):
    return _kkey((g[0] * k[0] + g[1] * k[1], g[2] * k[0] + g[3] * k[1]))


def _run(d):
    return d.get('file') or (d['U'], d['x'], d['tw'], d.get('tp'))


def _family(d):
    return d['U'], d['x'], d.get('tp'), d.get('geo')


def distinct(rows, ref=None):
    """Merge symmetry copies: one row per orbit of the point-group (D4) operations g on (twist, k). A k grid is a coset of the
    reciprocal superlattice, so g maps run A (one twist) onto run B of the same U, x, t' and cluster exactly when it maps A's
    grid onto B's: B = A for the operations that preserve the twist, B = the equivalent twist otherwise (the 3x3 twist grid at
    x = 1/8 has three inequivalent twists). g must also map the equal-time eps_q~ (exact, no Lanczos noise) onto itself at
    every k to EQTOL: a ground state of nonzero momentum or a degenerate multiplet can break the lattice symmetry (4x4 x = 1/8
    twist (1, 1)). Copies then agree in every equal-time quantity; weak phi near the 1.5t window edge can still differ by ~1%
    (Lanczos), which no longer splits them. Grids are read from ref + rows; when rows is a filtered subset (one side of mu,
    antinodal k, ...), pass the unfiltered rows as ref. (Until 2026-12-16 copies were merged on wedge point + eps_q~, eps_phi
    rounded to 1e-6, which split copies whose weak phi differed in the 6th digit: t' test at x = 1/4, 78 -> 69 distinct
    points at t' = -0.2t and 100 -> 98 at -0.4t, strong counts unchanged.)"""
    grids, fam = {}, {}
    for d in list(ref or []) + list(rows):
        r = _run(d)
        grids.setdefault(r, {})[_kkey(d['k'])] = d['eq']
        fam[r] = _family(d)
    ops = {}
    for r, G in grids.items():
        ops[r] = []
        for g in _D4:
            img = {_gk(g, k): e for k, e in G.items()}
            ops[r] += [(g, r2) for r2, G2 in grids.items() if fam[r2] == fam[r] and set(G2) == set(img)
                       and all(abs(G2[k] - e) <= EQTOL * max(1.0, abs(e)) for k, e in img.items())]
    seen, out = set(), []
    for d in rows:
        r, k = _run(d), _kkey(d['k'])
        if (r, k) in seen:
            continue
        seen |= {(r2, _gk(g, k)) for g, r2 in ops[r]}
        out.append(dict(d, kw=wedge(d['k']).tolist()))
    return out


def twist_aniso(S):
    """Per-twist fit of eps_q~(k) to 1, cos kx, cos ky, cos kx cos ky: coefficients and rms residual."""
    k = np.pi * np.array([d['k'] for d in S])
    y = np.array([d['eq'] for d in S])
    A = np.stack([np.ones(len(k)), np.cos(k[:, 0]), np.cos(k[:, 1]), np.cos(k[:, 0]) * np.cos(k[:, 1])], 1)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return c, float(np.sqrt(np.mean((y - A @ c) ** 2)))


def report(rows):
    L = [__doc__.strip().splitlines()[0], '']
    mult = sorted({(d['U'], d['x'], d['tw'], round(d['S'], 2)) for d in rows if multiplet(d)})
    rows = [d for d in rows if not multiplet(d)]
    unchk = sorted({(d['U'], d['x'], d['tw']) for d in rows if d.get('S') is None})
    L += ['Excluded, spin-multiplet ground state (U, x, tw, S): ' + '; '.join(str(t) for t in mult),
          f'Kept but not checked for a multiplet (no spin file): {len(unchk)} runs: ' + '; '.join(str(t) for t in unchk), '']
    strong = lambda d: d.get('g2', 0) >= STRONG
    weak = lambda d: 'g2' in d and d['g2'] <= WEAK
    sets = sorted({(d['U'], d['x']) for d in rows})
    L.append('A. Twist baseline. Per twist, eps_q~(k) = c0 + cx cos kx + cy cos ky + cxy cos kx cos ky: a smooth band in each twist')
    L.append('   (rms column) whose anisotropy cx/cy changes from twist to twist, so pooled twists are not samples of one band.')
    L.append('   U    x      twists | per twist: cx/cy (rms)')
    for U, x in sets:
        tws = sorted({d['tw'] for d in rows if d['U'] == U and d['x'] == x})
        parts = []
        for tw in tws:
            c, rms = twist_aniso([d for d in rows if d['U'] == U and d['x'] == x and d['tw'] == tw])
            parts.append(f'{c[1]:+.2f}/{c[2]:+.2f} ({rms:.3f})')
        L.append(f'   {U:<4.0f} {x:.4f} {len(tws):3d} | ' + '  '.join(parts))
    L += ['', 'B. Each phi against the electron + spin-excitation levels of its own twist (sets with spin spectra; distinct points).',
          '   d = eps_phi - T (T: lowest level); dlev, dnull: nearest of all levels (3 x 3 per q) and its random-energy null;',
          '   dlev1, dnull1: the same with only the lowest level per q; share: phi in the Sigma_q~ addition weight in (0, 1.5t].',
          '   class    U    x      n | frac d<0 | median d | d 10-90% | dlev/dnull | dlev1/dnull1 | frac dlev1<dnull1 | share']
    for U, x in sets:
        R = distinct([d for d in rows if d['U'] == U and d['x'] == x and 'd' in d], rows)
        for name, cls in (('strong', strong), ('weak  ', weak)):
            S = [d for d in R if cls(d)]
            if not S:
                continue
            g = lambda key: np.array([d[key] for d in S])
            dd = g('d')
            L.append(f'   {name} {U:<4.0f} {x:.4f} {len(S):3d} | {np.mean(dd < 0):.2f} | {np.median(dd):+.3f} | '
                     f'[{np.percentile(dd, 10):+.2f}, {np.percentile(dd, 90):+.2f}] | {np.median(g("dlev")):.3f}/{np.median(g("dnull")):.3f} | '
                     f'{np.median(g("dlev1")):.3f}/{np.median(g("dnull1")):.3f} | {np.mean(g("dlev1") < g("dnull1")):.2f} | {np.median(g("share")):.2f}')
    L += ['', 'C. Does phi track its own continuum edge across twists? Pairs of distinct strong points from different twists',
          '   within 0.2 pi: median |Delta eps_phi|, |Delta T|, |Delta d|; corr(Delta eps_phi, Delta T) over the pairs.',
          '   U    x      pairs | |D eps_phi| | |D T| | |D d| | corr']
    for U, x in sets:
        S = [d for d in distinct([d for d in rows if d['U'] == U and d['x'] == x and 'd' in d], rows) if strong(d)]
        de, dT = [], []
        for i in range(len(S)):
            for j in range(i + 1, len(S)):
                if S[i]['tw'] != S[j]['tw'] and np.linalg.norm(np.array(S[i]['kw']) - np.array(S[j]['kw'])) < 0.2 * np.pi:
                    de.append(S[i]['ephi'] - S[j]['ephi'])
                    dT.append(S[i]['T'] - S[j]['T'])
        if len(de) < 3:
            continue
        de, dT = np.array(de), np.array(dT)
        L.append(f'   {U:<4.0f} {x:.4f} {len(de):5d} | {np.median(np.abs(de)):.3f} | {np.median(np.abs(dT)):.3f} | '
                 f'{np.median(np.abs(de - dT)):.3f} | {np.corrcoef(de, dT)[0, 1]:+.2f}')
    L += ['', 'E. Antinodal Fermi-surface momenta (free band within 0.5t of its mu at this density, within 20 deg of an axis):',
          '   class    U    x      n | frac d<0 | median d | max d | share']
    for U, x in sets:
        R = distinct([d for d in rows if d['U'] == U and d['x'] == x and 'd' in d and d.get('an')], rows)
        for name, cls in (('strong', strong), ('weak  ', weak), ('all   ', lambda d: True)):
            S = [d for d in R if cls(d)]
            if S:
                dd = np.array([d['d'] for d in S])
                L.append(f'   {name} {U:<4.0f} {x:.4f} {len(S):3d} | {np.mean(dd < 0):.2f} | {np.median(dd):+.3f} | {dd.max():+.3f} | '
                         f'{np.median([d["share"] for d in S]):.2f}')
    L += ['', 'D. per strong distinct point: U x tw k(wedge, /pi) | eps_phi g2 share | eq | T d dlev1 dnull1 | s1 f1 | gap']
    for U, x in sets:
        R = distinct([d for d in rows if d['U'] == U and d['x'] == x], rows)
        for d in sorted([d for d in R if strong(d)], key=lambda d: tuple(d['kw'])):
            kw = np.array(d['kw']) / np.pi
            tl = (f"{d['T']:+.3f} {d['d']:+.3f} {d['dlev1']:.3f} {d['dnull1']:.3f}" if 'd' in d else '-')
            L.append(f"   U{U:<3.0f} x={x:.4f} tw{d['tw']} ({kw[0]:.3f},{kw[1]:.3f}){'*' if d.get('an') else ' '} | {d['ephi']:+.3f} {d['g2']:.2f} {d['share']:.2f} | "
                     f"{d['eq']:+.3f} | {tl} | {d['s1']:+.3f} {d['f1']:.2f} | {d['gap']:.3f}")
    return '\n'.join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nproc', type=int, default=6)
    p.add_argument('--report', action='store_true')
    p.add_argument('--set', choices=sorted(SETS), default='tw4x4', help='tw4x4: ed2d_tw4x4; tw20: twist20_sym.py output')
    p.add_argument('--res', default=RES, help='folder holding the G_c and spin folders of the set')
    A = p.parse_args()
    global SPIN_DIR
    gdir, sdir, ends, tag = SETS[A.set]
    SPIN_DIR = os.path.join(A.res, sdir)
    ROWS = os.path.join(OUT, f'{tag}_rows.json')
    if not A.report:
        files = sorted(f for f in glob.glob(os.path.join(A.res, gdir, '*tpm0.3_tAA1_tAB1_tBB1_U*.npz'))
                       if any(f.endswith(t) for t in ends)
                       and os.path.basename(f).split('_U')[1].split('_')[0] in ('8', '12', '16'))
        rows, tout = [], []
        with Pool(A.nproc) as pool:
            for res in pool.imap_unordered(analyze, files):
                if 'timeout' in res:
                    tout.append(res['timeout'])
                    print('TIMEOUT', res['timeout'], flush=True)
                else:
                    rows += res['rows']
                    print('done', len(rows), flush=True)
        json.dump(dict(rows=rows, timeout=tout), open(ROWS, 'w'))
    D = json.load(open(ROWS))
    txt = report(D['rows'])
    if D['timeout']:
        txt += '\n\nskipped (time limit): ' + ', '.join(D['timeout'])
    print(txt)
    open(os.path.join(OUT, f'{tag}.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
