"""Momentum-transfer resolution of the spin content of the Sigma_c poles (from dev/pole_fields.py output).

The two-site spin composites over all offsets d span the same space as the one-boson composites c_{k-p} S_p over all
transfers p of the periodic cluster:
    z_p = sum_{d != 0} e^{i p.d} c_{j,up} S^z_{j+d},   f_p = sum_{d != 0} e^{i p.d} S^-_{j+d} c_{j,dn}
(the d = 0 term lies in span{e, d}). Content of span{e, d, z_p, f_p : p in a set of stars}, cumulative from Q outward,
and of each star alone (with e, d). Each p of a star enters separately (not only its s-wave combination).
Complex coefficients: S' = C^H S C, B' = C^H B (S_ij = (F_i|F_j), B_ij = (F_i|Psi_j)).

  python dev/pole_fields_p.py results/pole_fields/*.npz [--out FILE]
"""
import argparse
import os

import numpy as np

STARS = [(1, 1), (1, 0.5), (0.5, 0.5), (1, 0), (0.5, 0), (0, 0)]       # units of pi, 4x4 periodic cluster
NAMES = ['Q', '(1,.5)', '(.5,.5)', '(1,0)', '(.5,0)', '0']


def star(p):
    return sorted({(sx * a, sy * b) for a, b in ((p[0], p[1]), (p[1], p[0])) for sx in (1, -1) for sy in (1, -1)})


def content(S, B, C, cut=1e-10):
    Ss = C.conj().T @ S @ C
    Bs = C.conj().T @ B
    w, V = np.linalg.eigh((Ss + Ss.conj().T) / 2)
    keep = w > cut * w.max()
    Z = V[:, keep].conj().T @ Bs
    return (np.abs(Z) ** 2 / w[keep, None]).sum(axis=0).real


def bases(labs):
    lab = [(s.split(':')[0], (int(s.split(':')[1]), int(s.split(':')[2]))) for s in labs]
    n = len(lab)
    idx = {l: i for i, l in enumerate(lab)}
    ds = sorted({d for t, d in lab if t in ('nu', 'nd', 'sf')})
    ed = []
    for key in (('c', (0, 0)), ('d', (0, 0))):
        u = np.zeros(n, complex); u[idx[key]] = 1; ed.append(u)

    def pf(p):
        z, f = np.zeros(n, complex), np.zeros(n, complex)
        for d in ds:
            ph = np.exp(1j * np.pi * np.dot(p, d))
            z[idx[('nu', d)]] += ph / 2; z[idx[('nd', d)]] -= ph / 2
            f[idx[('sf', d)]] += ph
        return [z, f]

    per = [[v for p in star(P) for v in pf(p)] for P in STARS]
    spin_all = []
    for d in ds:
        u = np.zeros(n, complex); u[idx[('nu', d)]] = 1; u[idx[('nd', d)]] = -1; spin_all.append(u)
        u = np.zeros(n, complex); u[idx[('sf', d)]] = 1; spin_all.append(u)
    out = {'ed': np.array(ed).T, 'spin': np.array(ed + spin_all).T}
    cum = list(ed)
    for name, vs in zip(NAMES, per):
        cum = cum + vs
        out['cum:' + name] = np.array(cum).T
        out['one:' + name] = np.array(ed + vs).T
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    lines = [__doc__.strip().splitlines()[0], 'cumulative from Q outward (incl. q~ = span{e,d}) | each star alone with e,d '
             '(minus q~ content) | check: all spin', '',
             f'{"run":34s} {"x":>5s} {"k/pi":>13s} {"s":>6s} {"share":>5s} | {"q~":>5s} '
             + ' '.join(f'{n:>7s}' for n in NAMES) + ' | ' + ' '.join(f'{n:>7s}' for n in NAMES) + f' | {"spin":>5s}']
    for fn in sorted(a.files):
        r = dict(np.load(fn))
        if int(r['N']) != 16:
            continue
        bs = bases(r['labs'])
        tag = os.path.basename(fn)[:34]
        x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
        for ik in r['kidx']:
            S, B = r[f'S_{ik}'], r[f'B_{ik}']
            c = {k: content(S, B, C) for k, C in bs.items()}
            k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            for j in range(len(r[f'pole_s_{ik}'])):
                q = c['ed'][j]
                lines.append(f'{tag:34s} {x:5.3f} ({k[0]:+.2f},{k[1]:+.2f}) {r[f"pole_s_{ik}"][j]:+6.2f} '
                             f'{r[f"pole_share_{ik}"][j]:5.2f} | {q:5.2f} '
                             + ' '.join(f'{c["cum:" + n][j]:7.2f}' for n in NAMES) + ' | '
                             + ' '.join(f'{c["one:" + n][j] - q:7.2f}' for n in NAMES) + f' | {c["spin"][j]:5.2f}')
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
