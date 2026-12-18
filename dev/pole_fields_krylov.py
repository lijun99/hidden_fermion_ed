"""Is the "else" of a Sigma_c pole in the next composite level? (dev/pole_fields.py run --kw [--krylov L] output)

W = complete two-site basis (contains K_3 = span{c, Lc, L^2 c}). KW = commutators [H, O] of every two-site composite O: all
three-site composites that H generates from W (spin strings of two flips, bond pairs, bond hopping, ...), each with a free
weight; W + KW contains K_4. By family: K(spin) = [H, spin composites], K(charge), K(pair) (K is linear, so spin = nu - nd,
sf; charge = nu + nd). l_n = n-th vector of the electron's chain (labels kr:n:0).
Columns: content of the pole operator Psi in q~ (span{e,d}), W, W + l_3, W + K(spin), W + K(charge), W + K(pair),
W + KW, W + KW + l_4 .. l_L; else = 1 - (last).

  python dev/pole_fields_krylov.py results/pole_fields_kw/*.npz [--out FILE]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pole_fields import subsets  # noqa: E402
from pole_fields_p import content  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    lines = [__doc__.strip().splitlines()[0], '']
    for fn in sorted(a.files):
        r = dict(np.load(fn))
        labs = list(r['labs'])
        n = len(labs)
        idx = {s: i for i, s in enumerate(labs)}
        kr = [i for i, s in enumerate(labs) if s.startswith('kr:')]
        kw = {int(s.split(':')[1]): i for i, s in enumerate(labs) if s.startswith('kw:')}
        if not kw and not kr:
            continue
        sub = subsets(labs)
        Wc = sub['all'].astype(complex)
        E = np.eye(n, dtype=complex)
        fam = {'spin': [], 'chrg': [], 'pair': []}
        for s, i in idx.items():
            t = s.split(':')[0]
            if t == 'nu' and kw:
                j = idx['nd:' + s.split(':', 1)[1]]
                fam['spin'].append(E[:, kw[i]] - E[:, kw[j]])
                fam['chrg'].append(E[:, kw[i]] + E[:, kw[j]])
            elif t == 'sf' and kw:
                fam['spin'].append(E[:, kw[i]])
            elif t == 'pr' and kw:
                fam['pair'].append(E[:, kw[i]])
        kwall = [E[:, i] for i in kw.values()]
        x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
        krn = [int(labs[i].split(':')[1]) for i in kr]
        cols = ['q~', 'W'] + (['+l3'] if 3 in krn else []) + (['+Ksp', '+Kch', '+Kpr', '+KW'] if kw else []) \
            + [f'+l{m}' for m in krn if m > 3]
        lines += [f'{os.path.basename(fn)}  x={x:.3f}',
                  f'{"k/pi":>13s} {"s":>6s} {"share":>5s} | ' + ' '.join(f'{c:>5s}' for c in cols) + f' | {"else":>5s} {"cond":>7s}']
        for ik in r['kidx']:
            S, B = r[f'S_{ik}'], r[f'B_{ik}']
            res = [content(S, B, sub['ed'].astype(complex)), content(S, B, Wc)]
            if 3 in krn:
                res.append(content(S, B, np.column_stack([Wc, E[:, kr[krn.index(3)]]])))
            if kw:
                for f in ('spin', 'chrg', 'pair'):
                    res.append(content(S, B, np.column_stack([Wc] + fam[f])))
                base = [Wc] + kwall
                res.append(content(S, B, np.column_stack(base)))
                for m, i in zip(krn, kr):
                    if m > 3:
                        base = base + [E[:, i]]
                        res.append(content(S, B, np.column_stack(base)))
            C = np.column_stack([Wc] + kwall) if kw else Wc
            Ss = C.conj().T @ S @ C
            w = np.linalg.eigvalsh((Ss + Ss.conj().T) / 2)
            cond = w.max() / w[w > 1e-10 * w.max()].min()
            k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            for j in range(len(r[f'pole_s_{ik}'])):
                lines.append(f'({k[0]:+.2f},{k[1]:+.2f}) {r[f"pole_s_{ik}"][j]:+6.2f} {r[f"pole_share_{ik}"][j]:5.2f} | '
                             + ' '.join(f'{c[j]:5.2f}' for c in res) + f' | {1 - res[-1][j]:5.2f} {cond:7.1e}')
        lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
