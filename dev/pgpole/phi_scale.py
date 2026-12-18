"""What sets eps_phi: threshold minus binding, against U (item 1 of the energy-scale follow-up; notes Sec. level_flow).

Twisted 4x4, t' = -0.3t, the nine twists with spin spectra (results/ed2d_spinq_tw4x4; U = 8, 12, 16 at x = 3/16, 1/4, and
U = 8 at x = 1/16, 1/8, 3/8 on three twists). Sample as pg_close/ephi_threshold3.py (paper Sec. III E binding paragraph): the
antinodal Fermi-surface momenta (free band within 0.5t of its mu at this density, within 20 deg of an axis).
Per point:
  eps_phi, g^2     the largest-residue pole of Sigma_q~ in (0, 1.5t] (as ephi_threshold3) and, if a strong Sigma_c pole exists,
                   the share-rule partner of hubbard_levels/level_flow (ephi_sh)
  T = min_q [E_add(k-q) + w_s(q)], q != 0, with E_add the lowest addition pole of G_c at k-q holding >= 5% of the addition weight
                   (from mu) and w_s(q) the lowest spin excitation holding >= 5% of S(q, w) (S = Sz + Sp + Sm); its parts at q*
  d = eps_phi - T  (binding: d < 0 below the factorized electron + spin-excitation threshold)
  spin scales of the run: w_s(Q), min_q w_s(q), and the first moments wbar(q) of S(q, w) at Q and averaged over q != 0
Then for every (twist, x, k) present at U = 8, 12 and 16 the exponents d ln(.)/d ln U (J = 4t^2/U gives -1).
  python phi_scale.py [--out results/pgpole/phi_scale.txt]   (writes phi_scale_rows.json too)
"""
import argparse
import glob
import json
import os
import signal
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pg_util import OUT, RES  # noqa: E402
from analyze_cf import lanczos_measure  # noqa: E402
from analyze_compress_nb import merge_spin0, poles  # noqa: E402
from analyze_sigpole import sigma_poles  # noqa: E402
from hubbard_levels import sigq_poles, W0  # noqa: E402

FR = 0.05
Q = np.array([np.pi, np.pi])


def low(P, W, fr=FR):
    if len(P) == 0:
        return np.nan
    o = np.argsort(P)
    P, W = P[o], W[o]
    m = W >= fr * W.sum()
    return P[m][0] if m.any() else np.nan


def mu0(n, tp=-0.3, L=600):
    k = np.linspace(-np.pi, np.pi, L, endpoint=False)
    kx, ky = np.meshgrid(k, k)
    e = np.sort((-2 * (np.cos(kx) + np.cos(ky)) - 4 * tp * np.cos(kx) * np.cos(ky)).ravel())
    return e[int(n / 2 * e.size)]


def kindex(ks, kv):
    d = np.abs(np.angle(np.exp(1j * (ks - kv))))
    j = np.where(d.sum(1) < 1e-6)[0]
    return j[0] if len(j) else None


def spin_poles(s, iq, E0):
    """Sz, S+ and S- poles at grid point iq, all stored channels: exp for complex twists, cos and sin for real ones."""
    ch = [(o, t) for o in ('Sz', 'Sp', 'Sm') for t in ('cos', 'sin', 'exp') if f'BP_{o}_{iq}_{t}' in s.files]
    if not ch:
        return np.array([]), np.array([])
    return (np.concatenate([s[f'BP_{o}_{iq}_{t}'] - E0 for o, t in ch]),
            np.concatenate([s[f'BW_{o}_{iq}_{t}'] for o, t in ch]))


def spin_scales(sf):
    s = np.load(sf)
    E0, qg = float(s['E0']), s['pgrid']
    ws, wbar = np.full(len(qg), np.nan), np.full(len(qg), np.nan)
    for iq in range(1, len(qg)):
        P, W = spin_poles(s, iq, E0)
        m = P > 1e-6
        if m.any():
            ws[iq] = low(P[m], W[m])
            wbar[iq] = np.sum(W[m] * P[m]) / W[m].sum()
    iQ = [i for i in range(len(qg)) if np.allclose(np.mod(qg[i], 2 * np.pi), np.pi)][0]
    return qg, ws, wbar, iQ


def analyze(sf):
    b = os.path.basename(sf)
    U = int(b.split('_U')[1].split('_')[0])
    tw = b.split('_tw')[1][:13]
    tag = b.split(f'_U{U}_')[1][:-4]
    esuf = {'n8_7': '_n8_7_s0', 'n7_6': '_n7_6_s0'}.get(tag, '_' + tag)
    ef = os.path.join(RES, 'ed2d_tw4x4', f'L1_4_0_L2_0_4_tw{tw}_tpm0.3_tAA1_tAB1_tBB1_U{U}{esuf}.npz')
    if not os.path.exists(ef):
        return []
    qg, ws, wbar, iQ = spin_scales(sf)
    from phi_twist import ground_spin   # here: phi_twist imports phi_scale
    Sg = ground_spin(sf)
    r = merge_spin0(ef)
    ks = r['ks']
    iks = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
    Eadd = {}
    for ik in iks:
        P, W = poles(r, ik, 'c')
        m = P > 0
        Eadd[ik] = low(P[m], W[m])
    x, m0 = 1 - float(r['n']), mu0(float(r['n']))
    out = []
    for ik in iks:
        kk = np.mod(ks[ik] + np.pi, 2 * np.pi) - np.pi
        kf = np.abs(kk)
        if not (abs(float(r['eps'][ik]) - m0) < 0.5 and np.degrees(np.arctan2(min(kf), max(kf))) < 20):
            continue
        P, W = poles(r, ik, 'c')
        W = W / W.sum()
        a, bb = lanczos_measure(P, W)
        e, Rq = sigq_poles(a, bb)
        up = (e > 0) & (e <= 1.5)
        if not up.any():
            continue
        jj = np.where(up)[0][np.argmax(Rq[up])]
        s, R = sigma_poles(P, W)
        c = R / (s ** 2 + W0 ** 2)
        j = int(np.argmax(c))
        f1, s1 = c[j] / c.sum(), s[j]
        cj = Rq / (s1 - e) ** 2
        jsh = int(np.argmax(cj))
        thr = []
        for iq in range(1, len(qg)):
            j2 = kindex(ks, ks[ik] - qg[iq])
            if j2 is not None and np.isfinite(Eadd.get(j2, np.nan)) and np.isfinite(ws[iq]):
                thr.append((Eadd[j2] + ws[iq], iq, Eadd[j2], ws[iq]))
        if not thr:
            continue
        thr.sort()
        T, iq, Ea, wq = thr[0]
        out.append(dict(U=U, tw=tw, x=round(x, 4), k=(kk / np.pi).round(3).tolist(), gap=float(r['ritz_gap']), S=Sg,
                        ephi=float(e[jj]), g2=float(Rq[jj]), ephi_sh=float(e[jsh]), g2_sh=float(Rq[jsh]), f1=float(f1), s1=float(s1),
                        T=float(T), q=(qg[iq] / np.pi).round(3).tolist(), Eadd_q=float(Ea), ws_q=float(wq), d=float(e[jj] - T),
                        Eadd_min=float(np.nanmin(list(Eadd.values()))), wsQ=float(ws[iQ]), ws_min=float(np.nanmin(ws[1:])),
                        wbarQ=float(wbar[iQ]), wbar_mean=float(np.nanmean(wbar[1:]))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=os.path.join(OUT, 'phi_scale.txt'))
    A = p.parse_args()

    def alarm(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, alarm)
    rows = []
    for sf in sorted(glob.glob(os.path.join(RES, 'ed2d_spinq_tw4x4', '*.npz'))):
        signal.alarm(150)
        try:
            rows += analyze(sf)
        except TimeoutError:
            print('TIMEOUT', os.path.basename(sf), flush=True)
        signal.alarm(0)
    json.dump(rows, open(os.path.join(OUT, 'phi_scale_rows.json'), 'w'))
    from phi_twist import multiplet
    mult = sorted({(d['U'], d['x'], d['tw'], round(d['S'], 2)) for d in rows if multiplet(d)})
    rows = [d for d in rows if not multiplet(d)]
    L = [__doc__.strip().splitlines()[0], f'{len(rows)} points', '',
         'Excluded, spin-multiplet ground state (U, x, tw, S): ' + '; '.join(str(t) for t in mult), '']
    # spin scales per run, against U (median over twists)
    L.append('spin scales per run (median over twists): U, x, n | w_s(Q), min_q w_s, wbar(Q), mean_q wbar | E_add,min (lowest addition over k)')
    runs = {}
    for d in rows:
        runs[(d['U'], d['x'], d['tw'])] = d
    for x in sorted(set(k[1] for k in runs)):
        for U in (8, 12, 16):
            S = [d for kk, d in runs.items() if kk[0] == U and kk[1] == x]
            if S:
                md = lambda key: np.nanmedian([d[key] for d in S])
                L.append(f'  U{U:<3d} x={x:.4f} {len(S):2d} | {md("wsQ"):.3f} {md("ws_min"):.3f} {md("wbarQ"):.3f} {md("wbar_mean"):.3f} | {md("Eadd_min"):+.3f}')
    L += ['', 'per point: U tw x k | eps_phi g2 (share-rule eps_phi) | T = E_add(k-q*) + w_s(q*) at q* | d = eps_phi - T | gap']
    for d in sorted(rows, key=lambda d: (d['tw'], d['x'], tuple(d['k']), d['U'])):
        L.append(f'  U{d["U"]:<3d} tw{d["tw"]} x={d["x"]:.4f} k=({d["k"][0]:+.2f},{d["k"][1]:+.2f}) | {d["ephi"]:+.3f} {d["g2"]:.2f} ({d["ephi_sh"]:+.3f}) | '
                 f'{d["T"]:+.3f} = {d["Eadd_q"]:+.3f} + {d["ws_q"]:.3f} q=({d["q"][0]:.2f},{d["q"][1]:.2f}) | {d["d"]:+.3f} | {d["gap"]:.3f}')
    # U tracks
    keyf = lambda d: (d['tw'], d['x'], tuple(d['k']))
    G = {}
    for d in rows:
        G.setdefault(keyf(d), {})[d['U']] = d
    L += ['', 'U tracks (same twist, x, k at U = 8, 12, 16; other U ignored): exponents d ln/d ln U; strong = g2 >= 0.70 at all three U']
    ex = {}
    for kk, g in sorted(G.items()):
        if not {8, 12, 16} <= set(g):
            continue
        strong = all(g[U]['g2'] >= 0.70 for U in (8, 12, 16))
        lu = np.log([8, 12, 16])
        line = f'  tw{kk[0]} x={kk[1]:.4f} k=({kk[2][0]:+.2f},{kk[2][1]:+.2f}) {"strong" if strong else "weak  "}'
        for key in ('ephi', 'T', 'Eadd_q', 'ws_q', 'wsQ', 'wbarQ', 'wbar_mean', 'g2'):
            v = np.array([g[U][key] for U in (8, 12, 16)])
            e_ = np.polyfit(lu, np.log(v), 1)[0] if np.all(v > 0) else np.nan
            ex.setdefault((key, strong), []).append(e_)
        dd = [g[U]['d'] for U in (8, 12, 16)]
        ex.setdefault(('-d', strong), []).append(np.polyfit(lu, np.log(-np.array(dd)), 1)[0] if all(v < 0 for v in dd) else np.nan)
        line += ' | ' + ' '.join(f'{key}=' + '/'.join(f'{g[U][key]:.3f}' for U in (8, 12, 16)) for key in ('ephi', 'T', 'Eadd_q', 'ws_q', 'd', 'g2'))
        L.append(line)
    L += ['', 'median exponents (n finite): J = 4t^2/U gives -1']
    for strong in (True, False):
        L.append('  ' + ('strong' if strong else 'weak  ') + ': ' + ', '.join(
            f'{key} {np.nanmedian(v):+.2f} ({np.isfinite(v).sum()})' for (key, st), v in ex.items() if st == strong))
    txt = '\n'.join(L)
    print(txt)
    open(A.out, 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
