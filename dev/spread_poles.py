"""Nature of the spread Sigma_c poles away from the antinode: cheap offline tests on stored 4x4 runs (no ED, no GPU).

Per Sigma_c pole (results/pole_fields, twisted 4x4, two-site Gram matrix S and overlaps B stored):
  else      1 - content in all two-site composites; summed with the weights lam_j (share of the slope) per run.
  q profile content of {e, d} + spin composites at one fluctuation momentum q, c_{k-q} S_q = {z_q, f_q} (offsets d != 0
            with weight e^{-iq.d}; q = 0 includes the global S^-_tot c_k, i.e. the split electron q_s, Eq. qsplit),
            minus that of {e, d}. q* = argmax over q != 0. The q contents overlap and do not add.
  B test    content of {e, d, q_s, chi_{q*}} against {e, d, q_s, chi_Q} and all two-site composites.
  A test    decoupled electron + spin-fluctuation energies at (k, q*): removal poles s < 0 against w_c(k - q*) - nu(q*),
            addition poles against w_c(k - q*) + nu(q*), with w_c the G_c poles (results/ed2d_tw4x4, same twist and
            filling, energies from mu) and nu the spin excitations S = S^zz + (S^+- + S^-+)/2 (results/ed2d_spinq_tw4x4).
            Null test: d* = |s - nearest strong combination| at q*, against its median dmed over all q != 0 and the
            rank rk of q* among the 15 q (1 = closest). Reported: the strongest combination (product weight) and the nearest combination with at least 5% of the
            strongest one's product weight, and the threshold (the strong combination closest to mu). s outside the decoupled
            support, closer to mu than the threshold, is bound below the two-particle continuum.
Rectangular 4x4 only (offsets reduced mod 4).
  python dev/spread_poles.py [--tw 0.3333_0.3333 0.3333_1.0000] [--n 7 6 5 8] [--out FILE]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dwave_content import TYPES, content, is_4x4  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PF = 'results/pole_fields/L1_4_0_L2_0_4_tw{}_tpm0.3_U8_n{}.npz'
CF = 'results/ed2d_tw4x4/L1_4_0_L2_0_4_tw{}_tpm0.3_tAA1_tAB1_tBB1_U8_n{}.npz'
SF = 'results/ed2d_spinq_tw4x4/L1_4_0_L2_0_4_tw{}_tpm0.3_tAA1_tAB1_tBB1_U8_n{}.npz'
STRONG = 0.05


def side_poles(r, ik):
    """G_c poles from mu at momentum index ik: {'m': removal, 'p': addition} (as analyze_spinq_conv.side_poles)."""
    E0, mu = float(r['E0']), float(r['mu'])
    out = {}
    for side, sgn in (('m', -1), ('p', 1)):
        P, W = [], []
        for t in ('cos', 'sin', 'exp'):
            key = f'P_{side}_{ik}_c_{t}'
            if key in r:
                P.append(sgn * (r[key] - E0) - mu)
                W.append(r[f'W_{side}_{ik}_c_{t}'])
        P, W = (np.concatenate(P), np.concatenate(W)) if P else (np.zeros(0), np.zeros(0))
        out[side] = (P[W > 1e-9], W[W > 1e-9])
    return out


def spin_poles(z, ip):
    E0 = float(z['E0'])
    P, W = [], []
    for op, c in (('Sz', 1.0), ('Sp', 0.5), ('Sm', 0.5)):
        for t in ('cos', 'sin', 'exp'):
            key = f'BP_{op}_{ip}_{t}'
            if key in z:
                P.append(z[key] - E0)
                W.append(c * z[f'BW_{op}_{ip}_{t}'])
    P, W = np.concatenate(P), np.concatenate(W)
    return P[W > 1e-9], W[W > 1e-9]


def kindex(ks, k):
    d = np.abs(np.mod(ks - k + np.pi, 2 * np.pi) - np.pi).sum(axis=1)
    j = int(np.argmin(d))
    assert d[j] < 1e-6, 'momentum not on the grid'
    return j


def field_tools(labs):
    lab = [(s.split(':')[0], (int(s.split(':')[1]), int(s.split(':')[2]))) for s in labs]
    idx = {l: i for i, l in enumerate(lab)}
    n = len(lab)
    ds = sorted({d for t, d in lab if t in TYPES})

    def u(t, d):
        v = np.zeros(n, complex)
        v[idx[(t, d)]] = 1
        return v

    ed = [u('c', (0, 0)), u('d', (0, 0))]

    def chi(q):
        """{z_q, f_q}: c_{k-q} S_q without its on-site part; q in units of pi/2."""
        ph = {d: np.exp(-1j * np.pi / 2 * np.dot(q, d)) for d in ds}
        return [sum(ph[d] * (u('nu', d) - u('nd', d)) for d in ds), sum(ph[d] * u('sf', d) for d in ds)]

    allf = ed + [u(t, d) for d in ds for t in TYPES]
    return ed, chi, allf


def combos(el, sp, s):
    """Decoupled energies w_c -/+ nu (removal / addition side chosen by the sign of s) and product weights."""
    P, W = el['m'] if s < 0 else el['p']
    sgn = -1 if s < 0 else 1
    e = (P[:, None] + sgn * sp[0][None, :]).ravel()
    w = (W[:, None] * sp[1][None, :]).ravel()
    return e, w / w.sum()


def run(tw, n, lines):
    fp, fc, fs = (os.path.join(ROOT, f.format(tw, n)) for f in (PF, CF, SF))
    if not all(os.path.exists(f) for f in (fp, fc, fs)):
        lines.append(f'== tw {tw} n {n}: missing input, skipped')
        return
    r, c, z = dict(np.load(fp)), dict(np.load(fc)), dict(np.load(fs))
    if not is_4x4(r):
        return
    assert abs(float(r['E0']) - float(c['E0'])) < 1e-6 and abs(float(r['E0']) - float(z['E0'])) < 1e-6, 'ground states differ'
    x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
    ed, chi, allf = field_tools(r['labs'])
    qs = [(a, b) for a in range(4) for b in range(4)]
    pgrid = z['pgrid']
    lines.append(f'== tw {tw}  x = {x:.4f}  (E0 {float(r["E0"]):.5f})')
    lines.append(f'  {"k/pi":>13s} {"s":>6s} {"share":>5s} | {"q~":>4s} {"all":>4s} {"else":>4s} | {"q_s":>4s} {"q*":>6s} '
                 f'{"+q*":>4s} {"Q":>4s} | {"qs+q*":>5s} {"qs+Q":>5s} | {"e_top":>6s} {"w_top":>5s} {"e_near":>6s} '
                 f'{"w_near":>6s} {"thr":>6s} {"nu*":>5s} | {"d*":>4s} {"dmed":>4s} {"rk":>2s}')
    lam_tot = lam_else = 0.0
    rows = []
    for ik in r['kidx']:
        S, B = r[f'S_{ik}'], r[f'B_{ik}']
        k = r['ks'][ik]
        kk = np.mod(k / np.pi + 1, 2) - 1
        c_ed = content(S, B, np.array(ed).T)
        c_all = content(S, B, np.array(allf).T)
        cq = {q: content(S, B, np.array(ed + chi(q)).T) - c_ed for q in qs}
        c_qsQ = content(S, B, np.array(ed + chi((0, 0)) + chi((2, 2))).T)
        for j, s in enumerate(r[f'pole_s_{ik}']):
            lam = r[f'pole_lam_{ik}'][j] * r[f'pole_share_{ik}'][j]
            lam_tot += lam
            lam_else += lam * (1 - c_all[j])
            qstar = max((q for q in qs if q != (0, 0)), key=lambda q: cq[q][j])
            c_qsq = content(S, B, np.array(ed + chi((0, 0)) + chi(qstar)).T)[j]
            # A: decoupled energies at (k, q*)
            pq = np.array(qstar) * np.pi / 2
            el = side_poles(c, kindex(c['ks'], k - pq))
            sp = spin_poles(z, kindex(pgrid, pq))
            e, w = combos(el, sp, s)
            top = int(np.argmax(w))
            strong = w >= STRONG * w.max()
            near = np.where(strong)[0][np.argmin(np.abs(e[strong] - s))]
            thr = e[strong][np.argmin(np.abs(e[strong]))]
            nu = sp[0][np.argmax(sp[1])]
            # null test: distance of s to the nearest strong combination for every q != 0; rank of q* among them
            dist = {}
            for q in qs:
                if q == (0, 0):
                    continue
                pq2 = np.array(q) * np.pi / 2
                e2, w2 = combos(side_poles(c, kindex(c['ks'], k - pq2)), spin_poles(z, kindex(pgrid, pq2)), s)
                st2 = w2 >= STRONG * w2.max()
                dist[q] = np.min(np.abs(e2[st2] - s))
            dstar = dist[qstar]
            rank = 1 + sum(dv < dstar for dv in dist.values())
            dmed = np.median(list(dist.values()))
            rows.append((c_all[j], cq[(0, 0)][j], cq[qstar][j], dstar, dmed, rank, abs(thr) - abs(s), lam))
            lines.append(f'  ({kk[0]:+.2f},{kk[1]:+.2f}) {s:+6.2f} {r[f"pole_share_{ik}"][j]:5.2f} | {c_ed[j]:4.2f} '
                         f'{c_all[j]:4.2f} {1 - c_all[j]:4.2f} | {cq[(0, 0)][j]:4.2f} ({qstar[0]},{qstar[1]}) '
                         f'{cq[qstar][j]:4.2f} {cq[(2, 2)][j]:4.2f} | {c_qsq:5.2f} {c_qsQ[j]:5.2f} | {e[top]:+6.2f} {w[top]:5.2f} '
                         f'{e[near]:+6.2f} {w[near]:6.2f} {thr:+6.2f} {nu:5.2f} | {dstar:4.2f} {dmed:4.2f} {rank:2d}')
    R = np.array(rows)
    lines.append(f'  median d* {np.median(R[:, 3]):.2f} vs median dmed {np.median(R[:, 4]):.2f}; median rank of q* '
                 f'{np.median(R[:, 5]):.0f}/15')
    lines.append(f'  slope-weighted else (sum lam_j share_j (1 - all) / sum lam_j share_j) = {lam_else / lam_tot:.2f}')


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument('--tw', nargs='+', default=['0.3333_0.3333', '0.3333_1.0000'])
    p.add_argument('--n', nargs='+', default=['8', '7', '6', '5'])
    p.add_argument('--out')
    a = p.parse_args()
    lines = [__doc__.strip().splitlines()[0], 'q in units of pi/2; contents beyond {e,d} for q_s, q*, Q; energies from mu in t', '']
    for tw in a.tw:
        for n in a.n:
            run(tw, n, lines)
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
