"""Single-pole (hidden-fermion) test of the electron self-energy, independent of any operator basis.

A hidden fermion f in the sense of Sakai et al. means G_c(k, z)^-1 = z - eps_k - V_k^2/(z - eps_f(k)) - (smooth rest), i.e. the
low-energy self-energy at each k is dominated by ONE pole. Per k, the exact pole decomposition of Sigma_c,
  Sigma_c(z) = Sigma_inf + sum_j R_j/(z - s_j),
is the spectrum of the continued-fraction tail (Jacobi matrix with the first level removed; R_j = b_1^2 |phi_j(0)|^2).
Contributions to the low-energy slope lam_c(w0) = sum_j c_j, c_j = R_j/(s_j^2 + w0^2), give per k:
  f1     largest single-pole share max_j c_j / lam_c
  fcl    share of the poles within +-delta of that dominant pole (a finite-cluster split of one broadened peak counts once)
  PR     participation ratio (sum c)^2 / sum c^2 (1 = single pole)
  s1, R1 position and residue of the dominant pole (eps_f(k) and V_k^2 of the would-be hidden fermion)
Per run: lam_c-weighted mean of f1/fcl over k (weights the k that carry low-energy self-energy), median PR, and the hottest k.
  python python/analyze_sigpole.py results/ed2d_scan/*.npz ... [--w0 0.3] [--delta 0.15] [--perk] [--out FILE]
"""
import argparse

import numpy as np

from analyze_cf import lanczos_measure
from analyze_compress_nb import merge_spin0, poles


def sigma_poles(P, W):
    a, b = lanczos_measure(P, W)
    n = min(len(a) - 1, len(b))
    T = np.diag(a[1:n + 1]) + np.diag(b[1:n], 1) + np.diag(b[1:n], -1)
    s, phi = np.linalg.eigh(T)
    return s, b[0] ** 2 * phi[0] ** 2


def kmeasures(P, W, w0, delta):
    s, R = sigma_poles(P, W)
    c = R / (s ** 2 + w0 ** 2)
    lam = c.sum()
    j = int(np.argmax(c))
    return dict(lam=lam, f1=c[j] / lam, fcl=c[np.abs(s - s[j]) <= delta].sum() / lam, PR=lam ** 2 / (c ** 2).sum(),
                s1=s[j], R1=R[j])


def tag_of(fn, r):
    nm = fn.split('/')[-1]
    geo = '4x4' if nm.startswith('L1_4_0_L2_0_4') else 'sh16' if nm.startswith('L1_4_1') else '18' if nm.startswith('L1_4_2') else '?'
    bc = ('tw' + ','.join('%.2f' % (t / np.pi) for t in r['theta'])) if bool(r['twisted']) else 'bc' + ''.join('%+d' % b for b in r['bc'])
    return f"{geo:4s} {bc:11s} U{float(r['U']):g} t'{float(r.get('tp', 0.0)):g}", 1 - float(r['n'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--w0', type=float, default=0.3)
    p.add_argument('--delta', type=float, default=0.15)
    p.add_argument('--perk', action='store_true')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    lines = [__doc__.strip().splitlines()[0], f'w0 = {a.w0:g}, cluster window delta = {a.delta:g}', '',
             f'{"run":31s} {"x":>6s} {"nk":>3s} | {"<f1>":>5s} {"<fcl>":>5s} {"medPR":>5s} | hottest k: '
             f'{"k/pi":>13s} {"lam_c":>7s} {"f1":>5s} {"fcl":>5s} {"PR":>5s} {"s1":>6s} {"R1":>6s}']
    perk, seen = [], set()
    for fn in sorted(a.files):
        r = merge_spin0(fn)
        if r is None:
            continue
        tag, x = tag_of(fn, r)
        if (tag, round(x, 4)) in seen:
            continue
        ks = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
        if not ks:
            continue
        seen.add((tag, round(x, 4)))
        rows = []
        for ik in ks:
            m = kmeasures(*poles(r, ik, 'c'), a.w0, a.delta)
            k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            rows.append((k, m))
            perk.append(f'{tag:31s} x={x:.3f} ({k[0]:+.2f},{k[1]:+.2f}) eps={float(r["eps"][ik]):+5.2f} '
                        + ' '.join(f'{key}={val:.3f}' for key, val in m.items()))
        g = lambda key: np.array([m[key] for _, m in rows])
        lam = g('lam')
        h = int(np.argmax(lam))
        kh, mh = rows[h]
        lines.append(f'{tag:31s} {x:6.3f} {len(rows):3d} | {np.average(g("f1"), weights=lam):5.2f} '
                     f'{np.average(g("fcl"), weights=lam):5.2f} {np.median(g("PR")):5.2f} | '
                     f'({kh[0]:+.2f},{kh[1]:+.2f}) {mh["lam"]:7.2f} {mh["f1"]:5.2f} {mh["fcl"]:5.2f} {mh["PR"]:5.2f} '
                     f'{mh["s1"]:+6.2f} {mh["R1"]:6.2f}')
    txt = '\n'.join(lines + (['', 'per k:'] + perk if a.perk else []))
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
