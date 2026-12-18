"""Check the SSH-type alternation of the electron's Lanczos coefficients (Sen, Wong, Mitchell, PRB 102, 081110 (2020)).

In their auxiliary-chain language Sigma_c = V^2/(z - e_1 - Delta_1), Delta_n = t_n^2/(z - e_{n+1} - Delta_{n+1}), so
V = b_0, e_n = a_n, t_n = b_n, and the Mott insulator has t_1 < t_2, t_3 < t_4, ... (weak first bond), with the Mott pole a zero
mode on the odd sites. Here, for every k of every run: b_0..b_6 from the exact continued fraction of A_c, and per run the
median over k of b_1/b_2, b_3/b_4, b_5/b_6 and the fraction of k with each ratio < 1.
  python dev/check_bn_alternation.py results/ed2d_scan/*.npz results/ed2d18/*.npz [--out FILE]
"""
import argparse
import os
import sys

import numpy as np

_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
from analyze_cf import lanczos_measure  # noqa: E402
from analyze_compress_nb import merge_spin0, poles  # noqa: E402


def tag(fn, r):
    nm = fn.split('/')[-1]
    geo = '4x4' if nm.startswith('L1_4_0_L2_0_4') else 'sh16' if nm.startswith('L1_4_1') else '18' if nm.startswith('L1_4_2') else '?'
    return (f"{geo:4s} {'tw' if bool(r['twisted']) else 'bc' + ''.join('%+d' % b for b in r['bc'])} U{float(r['U']):g} "
            f"t'{float(r.get('tp', 0.0)):g} x={1 - float(r['n']):.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    lines = ['b_n alternation of the electron continued fraction (b_n couples levels n and n+1; b_0 = V).',
             'columns: median over k of b_0, b_1/b_2, b_3/b_4, b_5/b_6 | fraction of k with b_1<b_2, b_3<b_4, b_5<b_6 | nk', '']
    rows_all = []
    for fn in sorted(a.files):
        r = merge_spin0(fn)
        if r is None:
            continue
        B = []
        for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
            P, W = poles(r, ik, 'c')
            _, b = lanczos_measure(P, W)
            if len(b) >= 7:
                B.append(b[:7])
        B = np.array(B)
        rat = np.stack([B[:, 1] / B[:, 2], B[:, 3] / B[:, 4], B[:, 5] / B[:, 6]], axis=1)
        med = np.median(rat, axis=0)
        frac = (rat < 1).mean(axis=0)
        t = tag(fn, r)
        rows_all.append(t)
        lines.append(f'{t:34s} | {np.median(B[:, 0]):5.2f} ' + ' '.join(f'{v:5.2f}' for v in med) + ' | '
                     + ' '.join(f'{v:4.2f}' for v in frac) + f' | {len(B)}')
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
