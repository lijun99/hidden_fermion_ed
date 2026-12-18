"""Split-electron decomposition of the Sigma_c pole content (from dev/pole_fields.py output).

On a finite cluster the two-site spin composites summed over all offsets contain the global operator S^-_tot c_{k,dn}:
for a singlet ground state its image is (-c_{k,up} psi, 0), the electron's particle part alone. Exactly
    c_R = d_k - sum_{d != 0} sf_d   (image (c psi, 0)),   c_A = c - c_R   (image (0, c^+ psi)),
and the direction q_s = n_A c_R - n_R c_A (orthogonal to c) is the R/A-split electron; in the atomic limit c_R -> e,
c_A -> d and q_s -> q~. Its content in a pole operator Psi = (s - K)^{-1} c is fixed by G_c alone,
G_R(s)^2 (1/n_R + 1/n_A) / (-G'(s)).
Columns: q~ (span{e,d}); qs (q_s alone); ed+qs; +chiQ; +near (Q, (1,1/2), (1/2,1/2), (1,0) pi stars, every p separately,
no (1/2,0), no p = 0: does not contain q_s); all (complete two-site basis); local = all - qs (orthogonal complement of
q_s in the complete basis); else = 1 - all.

  python dev/pole_fields_split.py results/pole_fields/*.npz [--out FILE]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pole_fields_p as P  # noqa: E402
from pole_fields import subsets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    lines = [__doc__.strip().splitlines()[0], '',
             f'{"run":34s} {"x":>5s} {"k/pi":>13s} {"s":>6s} {"share":>5s} | {"q~":>5s} {"qs":>5s} {"ed+qs":>5s} {"+chiQ":>5s} '
             f'{"+near":>5s} {"all":>5s} | {"local":>5s} {"else":>5s} | {"near":>5s} {"chiQ":>5s}']
    for fn in sorted(a.files):
        r = dict(np.load(fn))
        if int(r['N']) != 16:
            continue
        labs = list(r['labs'])
        n = len(labs)
        idx = {s: i for i, s in enumerate(labs)}
        bs = P.bases(labs)
        sub = subsets(labs)
        c = np.zeros(n, complex); c[idx['c:0:0']] = 1
        cR = np.zeros(n, complex); cR[idx['d:0:0']] = 1
        for s in labs:
            if s.startswith('sf:'):
                cR[idx[s]] -= 1
        near = np.concatenate([bs['cum:(1,0)']], axis=1)                     # e, d + stars Q .. (1,0), every p
        tag = os.path.basename(fn)[:34]
        x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
        for ik in r['kidx']:
            S, B = r[f'S_{ik}'], r[f'B_{ik}']
            nR = (cR.conj() @ S @ cR).real
            qs = (1 - nR) * cR - nR * (c - cR)
            ed = sub['ed'].astype(complex)
            chiQ = sub['chiQ'].astype(complex)
            cont = {
                'q~': P.content(S, B, ed), 'qs': P.content(S, B, qs[:, None]),
                'ed+qs': P.content(S, B, np.column_stack([ed, qs])),
                '+chiQ': P.content(S, B, np.column_stack([chiQ, qs])),
                '+near': P.content(S, B, np.column_stack([near, qs])),
                'all': P.content(S, B, sub['all'].astype(complex)),
                'near': P.content(S, B, near), 'chiQ': P.content(S, B, chiQ)}
            k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            for j in range(len(r[f'pole_s_{ik}'])):
                v = {key: val[j] for key, val in cont.items()}
                lines.append(f'{tag:34s} {x:5.3f} ({k[0]:+.2f},{k[1]:+.2f}) {r[f"pole_s_{ik}"][j]:+6.2f} '
                             f'{r[f"pole_share_{ik}"][j]:5.2f} | {v["q~"]:5.2f} {v["qs"]:5.2f} {v["ed+qs"]:5.2f} '
                             f'{v["+chiQ"]:5.2f} {v["+near"]:5.2f} {v["all"]:5.2f} | {v["all"] - v["qs"]:5.2f} '
                             f'{1 - v["all"]:5.2f} | {v["near"]:5.2f} {v["chiQ"]:5.2f}')
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
