"""Kondo-mapping test, part A: the strong low-energy pole of Sigma_c in every doped Hubbard run, read as a three-level problem.

Mapping (positional): c -> c, q~ -> f, the dominant pole phi of Sigma_q~ -> the f electron's own composite (q~_f / Kondo composite).
Per run and momentum with a strong single low-energy pole of Sigma_c (f1 >= F1MIN, |s1| <= SMAX), record
  V^2 = b0^2, eps_q~ = a1, the pole phi of Sigma_q~ with the largest share c_j ~ R_j/(s1-e_j)^2 of the pole beyond q~ (poles kept if Sigma_q~ has a pole on the side of s1 with |e| in (|s1|, 1.5t]): eps_phi, g^2,
  B = Re(rest of Sigma_q~) at mu (static background), Delta = eps_q~ + B - eps_phi,
  exact s1 and w = R1/V^2 (q~ weight of the pole), and the dressed three-level prediction (s_LR, w_LR) from
  [[eps_q~ + B, g], [g, eps_phi]].
Kondo-lattice (slave-boson) reading of the same pole: Sigma_c ~ V^2 w/(z - s1); Kondo pinning would keep s1 within ~T* of mu
whatever eps_phi does, with s1 proportional to w (both ~ T_K), and an exponential dependence on the exchange coupling.
Level repulsion: s1 = eps_phi - g^2/Delta (to leading order), w = g^2/Delta^2, algebraic in all parameters.
  python hubbard_levels.py [--out FILE]
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pg_util import OUT, REPO  # noqa: E402,F401  (puts python/ on sys.path)
from analyze_cf import lanczos_measure  # noqa: E402
from analyze_compress_nb import merge_spin0, poles  # noqa: E402
from analyze_sigpole import sigma_poles  # noqa: E402

W0, F1MIN, SMAX, WIN = 0.3, 0.5, 0.6, 1.5


def sigq_poles(a, b):
    n = min(len(a) - 2, len(b) - 1)
    T = np.diag(a[2:n + 2]) + np.diag(b[2:n + 1], 1) + np.diag(b[2:n + 1], -1)
    e, v = np.linalg.eigh(T)
    return e, b[1] ** 2 * v[0] ** 2


def tag(fn, r):
    nm = os.path.basename(fn)
    geo = '4x4' if nm.startswith('L1_4_0_L2_0_4') else 'sh16' if nm.startswith('L1_4_1') else '18' if nm.startswith('L1_4_2') else '?'
    bc = ('tw' + ','.join('%.2f' % (t / np.pi) for t in r['theta'])) if bool(r['twisted']) else 'bc' + ''.join('%+d' % b for b in r['bc'])
    return geo, bc


def analyze(fn):
    if 'tAB0.' in fn or 'tBB0.' in fn:          # downfolded-model runs: skip
        return []
    r = merge_spin0(fn)
    if r is None:
        return []
    x = 1 - float(r['n'])
    if x < 1e-3:
        return []
    geo, bc = tag(fn, r)
    U, tp = float(r['U']), float(r.get('tp', 0.0))
    out = []
    for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
        P, W = poles(r, ik, 'c')
        W = W / W.sum()
        s, R = sigma_poles(P, W)
        c = R / (s ** 2 + W0 ** 2)
        j = int(np.argmax(c))
        f1, s1, R1, lam = c[j] / c.sum(), s[j], R[j], c.sum()
        if f1 < F1MIN or abs(s1) > SMAX:
            continue
        a, b = lanczos_measure(P, W)
        V2, eq = b[0] ** 2, a[1]
        e, Rq = sigq_poles(a, b)
        side = np.sign(s1) if abs(s1) > 1e-6 else 1.0
        m = (np.sign(e) == side) & (np.abs(e) > abs(s1)) & (np.abs(e) <= WIN)
        if not m.any():                           # sample: poles with a Sigma_q~ pole beyond them on their side (362 of 378)
            continue
        cj = Rq / (s1 - e) ** 2                   # composition of the pole's non-q~ part over the poles of Sigma_q~
        cj = cj / cj.sum()
        jj = int(np.argmax(cj))                   # phi: the pole of Sigma_q~ with the largest share (App. I)
        ephi, g2 = e[jj], Rq[jj]
        wsame = (np.sign(e) == side) & (np.abs(e) <= WIN)
        share = g2 / Rq[wsame].sum()
        er, Rr = np.delete(e, jj), np.delete(Rq, jj)
        B = np.sum(Rr / (0.0 - er))
        H = np.array([[eq + B, np.sqrt(g2)], [np.sqrt(g2), ephi]])
        ev, vv = np.linalg.eigh(H)
        i = int(np.argmin(np.abs(ev - s1)))       # the level that corresponds to the exact pole
        comp, ncomp, compphi = cj.max(), 1 / np.sum(cj ** 2), cj[jj]
        k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
        out.append(dict(geo=geo, bc=bc, U=U, tp=tp, x=x, k=k, lam=lam, f1=f1, s1=s1, w=R1 / V2, V2=V2, eq=eq, B=B,
                        ephi=ephi, g2=g2, share=share, comp=comp, ncomp=ncomp, compphi=compphi, Delta=eq + B - ephi, sLR=ev[i], wLR=vv[0, i] ** 2))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=None)
    A = p.parse_args()
    files = []
    for d in ('ed2d_scan', 'ed2d18', 'ed2d_tw4x4', 'ed2d_twpole'):
        files += sorted(glob.glob(os.path.join(REPO, 'results', d, '*.npz')))
    from multiprocessing import Pool
    with Pool(8) as pool:
        rows = [d for part in pool.map(analyze, files) for d in part]
    L = [__doc__.strip().splitlines()[0], f'w0 = {W0}, f1 >= {F1MIN}, |s1| <= {SMAX}t, phi window {WIN}t; {len(rows)} poles', '']
    L.append(f'{"run":28s} {"x":>5s} {"k/pi":>13s} {"lam":>6s} {"f1":>4s} | {"s1":>6s} {"w":>5s} | {"eps_q":>6s} {"B":>6s} '
             f'{"e_phi":>6s} {"g2":>5s} {"shr":>4s} {"Delta":>6s} | {"s_LR":>6s} {"w_LR":>5s} | {"g2/D":>5s} {"comp":>4s} {"Ncmp":>4s}')
    for d in rows:
        L.append(f'{d["geo"]:4s} {d["bc"]:12s} U{d["U"]:<3g} t\'{d["tp"]:<4g} {d["x"]:5.3f} ({d["k"][0]:+.2f},{d["k"][1]:+.2f}) '
                 f'{d["lam"]:6.2f} {d["f1"]:4.2f} | {d["s1"]:+6.3f} {d["w"]:5.3f} | {d["eq"]:+6.2f} {d["B"]:+6.2f} '
                 f'{d["ephi"]:+6.3f} {d["g2"]:5.2f} {d["share"]:4.2f} {d["Delta"]:6.2f} | {d["sLR"]:+6.3f} {d["wLR"]:5.3f} | '
                 f'{d["g2"] / d["Delta"]:5.3f} {d["compphi"]:4.2f} {d["ncomp"]:4.1f}')
    g = lambda key, sel=rows: np.array([d[key] for d in sel])
    if rows:
        s1, ephi, w, sLR, wLR = g('s1'), g('ephi'), g('w'), g('sLR'), g('wLR')
        L += ['', 'Summary over all strong poles']
        L.append(f'  three-level fidelity: median |s_LR - s1| = {np.median(np.abs(sLR - s1)):.3f}t (90th pct '
                 f'{np.percentile(np.abs(sLR - s1), 90):.3f}t); median w_LR/w = {np.median(wLR / w):.2f} '
                 f'(10-90 pct {np.percentile(wLR / w, 10):.2f}-{np.percentile(wLR / w, 90):.2f}); median phi share of '
                 f'Sigma_q~ weight on its side = {np.median(g("share")):.2f}')
        L.append(f'  composition of the pole beyond q~: share in phi median {np.median(g("compphi")):.2f} (10-90 pct '
                 f'{np.percentile(g("compphi"), 10):.2f}-{np.percentile(g("compphi"), 90):.2f}); effective number of composites '
                 f'median {np.median(g("ncomp")):.2f} (10-90 pct {np.percentile(g("ncomp"), 10):.2f}-{np.percentile(g("ncomp"), 90):.2f})')
        for lab, sel in (('s1 > 0', s1 > 0), ('s1 < 0', s1 < 0)):
            if sel.sum() >= 3:
                sl, ic = np.polyfit(ephi[sel], s1[sel], 1)
                L.append(f'  pinning ({lab}, {sel.sum()} poles): s1 vs eps_phi slope {sl:.2f}, corr '
                         f'{np.corrcoef(ephi[sel], s1[sel])[0, 1]:.2f}; s1 vs w corr {np.corrcoef(w[sel], np.abs(s1[sel]))[0, 1]:.2f}; '
                         f'|s1|/w median {np.median(np.abs(s1[sel]) / w[sel]):.2f}t (10-90 pct '
                         f'{np.percentile(np.abs(s1[sel]) / w[sel], 10):.2f}-{np.percentile(np.abs(s1[sel]) / w[sel], 90):.2f})')
        # U scans: same geometry, bc, x, k at U = 8, 12, 16
        L += ['', 'U scans (same cluster, twist, doping and momentum): eps_phi, s1, shift = eps_phi - s1, g2/Delta, w, Delta']
        keyf = lambda d: (d['geo'], d['bc'], d['tp'], round(d['x'], 4), tuple(np.round(d['k'], 2)))
        groups = {}
        for d in rows:
            groups.setdefault(keyf(d), {})[d['U']] = d
        expo = []
        for kk, gd in sorted(groups.items()):
            if len(gd) < 3:
                continue
            Us = sorted(gd)
            L.append(f'  {kk[0]} {kk[1]} t\'{kk[2]:g} x={kk[3]:.3f} k=({kk[4][0]:+.2f},{kk[4][1]:+.2f})')
            for U in Us:
                d = gd[U]
                L.append(f'     U={U:<3g} eps_phi {d["ephi"]:+.3f}  s1 {d["s1"]:+.3f}  shift {d["ephi"] - d["s1"]:+.3f}  '
                         f'g2/Delta {d["g2"] / d["Delta"]:.3f}  w {d["w"]:.3f}  Delta {d["Delta"]:.2f}  g2 {d["g2"]:.2f}')
            lu = np.log(Us)
            for key in ('ephi', 's1', 'shift', 'w'):
                v = np.array([gd[U]['ephi'] - gd[U]['s1'] if key == 'shift' else gd[U][key] for U in Us])
                if np.all(v > 0):
                    expo.append((key, np.polyfit(lu, np.log(v), 1)[0]))
        if expo:
            L.append('  power-law exponents d ln(quantity)/d ln U over U = 8-16 (exchange J = 4t^2/U gives -1; a Kondo scale '
                     'exp(-c U) gives an exponent that grows with U, -cU = -1 at U = 1/c):')
            for key in ('ephi', 's1', 'shift', 'w'):
                v = [e for kk, e in expo if kk == key]
                if v:
                    L.append(f'     {key:6s}: median {np.median(v):+.2f}, range {min(v):+.2f} to {max(v):+.2f} ({len(v)} sets)')
    txt = '\n'.join(L)
    print(txt)
    if A.out:
        open(A.out, 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
