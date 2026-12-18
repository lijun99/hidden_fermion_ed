"""Strong low-energy poles of Sigma_c below mu (App. I: 198 of 362) against those above (164): three checks.

Same pole selection as dev/pgpole/hubbard_levels.py (f1 >= 0.5, |s1| <= 0.6t, w0 = 0.3t; doped Hubbard runs of ed2d_scan,
ed2d18, ed2d_tw4x4, ed2d_twpole). Energies from mu.
 1. Where the zero sits: the strongest G_c poles just below and just above s1 (within 1.5t, weight >= 2% of the strongest there),
    each labeled removal (R) or addition (A); weight of G_c between s1 and mu (the coherent part cut off by the zero) and on
    the far side of s1 within 1.5t.
 2. Partner: phi = the pole of Sigma_q~ that dominates the pole's non-q~ part, c_j ~ R_j/(s1 - e_j)^2 (exact composition),
    on either side; 2x2 [[eps_q~ + B, g], [g, eps_phi]] with B = rest of Sigma_q~ at mu (no input from the pole) and at s1.
    Also the App. I same-side partner, for comparison.
 3. c-q~-phi block: [[a0, V, 0], [V, eps_q~ + B, g], [0, g, eps_phi]] (B at mu, phi from 2): its G_c poles bracketing s1
    against the exact ones of check 1 (position and weight).
  python below_mu.py [--nproc N] [--out FILE]   (run from dev/pgpole/; writes results/pgpole/below_mu_out.txt and .json)
Paper: Sec. III E and Appendix I, the 198 poles below mu (the 362 with a finite sLR_same).
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hubbard_levels as h  # noqa: E402
from analyze_compress_nb import merge_spin0  # noqa: E402
from analyze_cf import lanczos_measure  # noqa: E402
from analyze_sigpole import sigma_poles  # noqa: E402

WIN, WREL = 1.5, 0.02


def poles_sides(r, ik, kind='c'):
    E0, mu = float(r['E0']), float(r['mu'])
    P, W, S = [], [], []
    for side, sgn in (('m', -1), ('p', 1)):
        for t in ('cos', 'sin', 'exp'):
            key = f'P_{side}_{ik}_{kind}_{t}'
            if key in r:
                P.append(sgn * (r[key] - E0) - mu); W.append(r[f'W_{side}_{ik}_{kind}_{t}']); S.append(np.full(len(r[key]), side))
    P, W, S = np.concatenate(P), np.concatenate(W), np.concatenate(S)
    return P, W / W.sum(), S


def bracket(P, W, S, s1):
    out = {}
    for name, m in (('lo', (P < s1) & (P > s1 - WIN)), ('hi', (P > s1) & (P < s1 + WIN))):
        if not m.any():
            out[name] = (np.nan, 0.0, '-'); continue
        Pm, Wm, Sm = P[m], W[m], S[m]
        strong = Wm >= WREL * Wm.max()
        j = np.where(strong)[0][np.argmin(np.abs(Pm[strong] - s1))]      # nearest strong pole on that side
        out[name] = (float(Pm[j]), float(Wm[j]), 'R' if Sm[j] == 'm' else 'A')
    return out


def block2(eq, B, g2, ephi, s1):
    ev, vv = np.linalg.eigh([[eq + B, np.sqrt(g2)], [np.sqrt(g2), ephi]])
    i = int(np.argmin(np.abs(ev - s1)))
    return float(ev[i]), float(vv[0, i] ** 2), i


def run(fn):
    if 'tAB0.' in fn or 'tBB0.' in fn:
        return []
    r = merge_spin0(fn)
    if r is None or 1 - float(r['n']) < 1e-3:
        return []
    geo, bc = h.tag(fn, r)
    out = []
    for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
        P, W, S = poles_sides(r, ik)
        s, R = sigma_poles(P, W)
        c = R / (s ** 2 + h.W0 ** 2); j = int(np.argmax(c))
        f1, s1, R1 = c[j] / c.sum(), float(s[j]), R[j]
        if f1 < h.F1MIN or abs(s1) > h.SMAX:
            continue
        a, b = lanczos_measure(P, W)
        V2, eq, a0 = b[0] ** 2, a[1], a[0]
        e, Rq = h.sigq_poles(a, b)
        d = dict(file=os.path.basename(fn), geo=geo, bc=bc, U=float(r['U']), tp=float(r.get('tp', 0.0)), x=1 - float(r['n']),
                 k=(np.mod(r['ks'][ik] / np.pi + 1, 2) - 1).tolist(), f1=float(f1), s1=s1, w=float(R1 / V2))
        # 1. where the zero sits
        br = bracket(P, W, S, s1)
        d['lo'], d['hi'] = br['lo'], br['hi']
        inner = (P > min(s1, 0)) & (P < max(s1, 0))
        d['w_inner'] = float(W[inner].sum())                              # G_c weight between s1 and mu
        outer = ((P < s1) & (P > s1 - WIN)) if s1 < 0 else ((P > s1) & (P < s1 + WIN))
        d['w_outer'] = float(W[outer].sum())
        # 2. partner by composition (either side), and the App. I same-side partner
        cj = Rq / (s1 - e) ** 2; cj = cj / cj.sum(); jj = int(np.argmax(cj))
        d.update(ephi=float(e[jj]), g2=float(Rq[jj]), comp=float(cj[jj]), ncomp=float(1 / np.sum(cj ** 2)))
        er, Rr = np.delete(e, jj), np.delete(Rq, jj)
        for lab, z in (('mu', 0.0), ('s1', s1)):
            B = float(np.sum(Rr / (z - er)))
            d[f'B_{lab}'] = B
            d[f'sLR_{lab}'], d[f'wLR_{lab}'], d[f'lev_{lab}'] = block2(eq, B, Rq[jj], e[jj], s1)
        side = np.sign(s1)
        m = (np.sign(e) == side) & (np.abs(e) > abs(s1)) & (np.abs(e) <= WIN)
        if m.any():
            j2 = np.where(m)[0][np.argmax(Rq[m])]
            B2 = np.sum(np.delete(Rq, j2) / (0.0 - np.delete(e, j2)))
            d['sLR_same'], d['wLR_same'], _ = block2(eq, B2, Rq[j2], e[j2], s1)
            d['comp_same'] = float(cj[j2])
        else:
            d['sLR_same'] = d['wLR_same'] = d['comp_same'] = float('nan')
        # 3. c - q~ - phi block (B at mu, phi by composition)
        H = np.array([[a0, np.sqrt(V2), 0], [np.sqrt(V2), eq + d['B_mu'], np.sqrt(Rq[jj])], [0, np.sqrt(Rq[jj]), e[jj]]])
        ev, vv = np.linalg.eigh(H)
        wc = vv[0] ** 2
        lo, hi = ev < s1, ev > s1
        d['g3_lo'] = (float(ev[lo][-1]), float(wc[lo][-1])) if lo.any() else (float('nan'), 0.0)
        d['g3_hi'] = (float(ev[hi][0]), float(wc[hi][0])) if hi.any() else (float('nan'), 0.0)
        d['a0'], d['eq'], d['V2'] = float(a0), float(eq), float(V2)
        out.append(d)
    return out


def med(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return np.median(v) if len(v) else np.nan


def pct(v, q):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return np.percentile(v, q) if len(v) else np.nan


def report(rows):
    L = [__doc__.strip().splitlines()[0], f'{len(rows)} poles', '']
    for name, S in (('ABOVE mu', [d for d in rows if d['s1'] > 0]), ('BELOW mu', [d for d in rows if d['s1'] < 0])):
        s1, w = np.array([d['s1'] for d in S]), np.array([d['w'] for d in S])
        L.append(f'== {name}: {len(S)} poles; tp=-0.3: {sum(d["tp"] < 0 for d in S)}; median s1 {med(s1):+.3f}t, w {med(w):.3f}')
        kinds = Counter(d['lo'][2] + '|' + d['hi'][2] for d in S)
        L.append('  1. zero between (lower|upper G_c pole): ' + ', '.join(f'{k} {v}' for k, v in kinds.most_common()))
        L.append(f'     median lower pole {med([d["lo"][0] for d in S]):+.3f}t (weight {med([d["lo"][1] for d in S]):.3f}), '
                 f'upper {med([d["hi"][0] for d in S]):+.3f}t ({med([d["hi"][1] for d in S]):.3f}); G_c weight between s1 and mu '
                 f'{med([d["w_inner"] for d in S]):.3f}, on the far side within {WIN}t {med([d["w_outer"] for d in S]):.3f}')
        ep = np.array([d['ephi'] for d in S])
        L.append(f'  2. partner by composition: share {med([d["comp"] for d in S]):.2f} (eff. number {med([d["ncomp"] for d in S]):.2f}); '
                 f'above the pole {np.mean(ep > s1):.2f}, above mu {np.mean(ep > 0):.2f}; median eps_phi - s1 {med(ep - s1):+.3f}t, '
                 f'g2 {med([d["g2"] for d in S]):.2f}, B(mu) {med([d["B_mu"] for d in S]):+.2f}t')
        for lab in ('mu', 's1'):
            sl = np.array([d[f'sLR_{lab}'] for d in S]); wl = np.array([d[f'wLR_{lab}'] for d in S])
            low = np.mean([d[f'lev_{lab}'] == 0 for d in S])
            err = np.abs(sl - s1)
            L.append(f'     2x2, B at {lab:2s}: |s_LR - s1| median {med(err):.3f}t (90th pct {pct(err, 90):.3f}), '
                     f'w_LR/w {med(wl / w):.2f} (10-90 {pct(wl / w, 10):.2f}-{pct(wl / w, 90):.2f}); lower level {low:.2f}')
        sl = np.array([d['sLR_same'] for d in S])
        L.append(f'     App. I same-side partner: share {med([d["comp_same"] for d in S]):.2f}, |s_LR - s1| median {med(np.abs(sl - s1)):.3f}t')
        for side in ('lo', 'hi'):
            ex = np.array([d[side][0] for d in S]); exw = np.array([d[side][1] for d in S])
            m3 = np.array([d['g3_' + side][0] for d in S]); m3w = np.array([d['g3_' + side][1] for d in S])
            L.append(f'  3. c-q~-phi block, G_c pole {"below" if side == "lo" else "above"} s1: model {med(m3):+.3f}t (weight {med(m3w):.3f}) '
                     f'vs exact {med(ex):+.3f}t ({med(exw):.3f}); |diff| median {med(np.abs(m3 - ex)):.3f}t')
        L.append('')
    # App. I sample: poles with a same-side Sigma_q~ pole beyond s1 within WIN (finite sLR_same); counting convention
    kept = [d for d in rows if np.isfinite(d['sLR_same'])]
    drop = [d for d in rows if not np.isfinite(d['sLR_same'])]
    L.append(f'== App. I sample: {len(kept)} of {len(rows)} (a Sigma_q~ pole beyond s1 on its side within {WIN}t); '
             f'dropped {len(drop)}, 2x2 position error max {max([abs(d["sLR_mu"] - d["s1"]) for d in drop], default=np.nan):.3f}t')
    key = lambda d: (d['file'], round(d['s1'], 4), round(d['w'], 4))     # symmetry-equivalent momenta give identical poles
    for name, S in (('above mu', [d for d in kept if d['s1'] > 0]), ('below mu', [d for d in kept if d['s1'] < 0])):
        D = list({key(d): d for d in S}.values())
        L.append(f'  {name}: {len(S)} poles, {len(D)} distinct; over distinct poles median |s_LR - s1| '
                 f'{med([abs(d["sLR_mu"] - d["s1"]) for d in D]):.3f}t, w_LR/w {med([d["wLR_mu"] / d["w"] for d in D]):.2f}, '
                 f'phi share {med([d["comp"] for d in D]):.2f}')
    return L


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--nproc', type=int, default=8)
    p.add_argument('--out', default=os.path.join(h.OUT, 'below_mu_out.txt'))
    A = p.parse_args()
    files = []
    for d in ('ed2d_scan', 'ed2d18', 'ed2d_tw4x4', 'ed2d_twpole'):
        files += sorted(glob.glob(os.path.join(h.REPO, 'results', d, '*.npz')))
    from multiprocessing import Pool
    with Pool(A.nproc) as pool:
        rows = [d for part in pool.map(run, files) for d in part]
    L = report(rows)
    open(A.out, 'w').write('\n'.join(L) + '\n')
    json.dump(rows, open(A.out.replace('.txt', '.json'), 'w'))
    print('\n'.join(L))
