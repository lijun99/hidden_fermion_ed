"""Content of the Sigma_c poles in s-, d- and p-wave nearest-neighbor composites, from stored pole_fields.py output.

Post-processing only (no ED, no GPU): uses the Gram matrix S and overlaps B of the two-site fields stored per momentum by
`pole_fields.py run`, and projects the poles onto combinations of the four nearest-neighbor offsets delta of the fields
nu = c_up n_up, nd = c_up n_dn and sf = c_dn S^- (App. nbfields of the paper):

  e-centered   sum_delta g_delta F_delta                    (Bloch phase on the electron site; g = s: x_o, x_s, s_f)
  f-centered   sum_delta g_delta e^{ik.delta} F_{-delta}    (Bloch phase on the fluctuation site)

with g = s (1,1,1,1), d (1,1,-1,-1), px, py over the bonds (+x, -x, +y, -y). The e-centered d-wave fields carry the form
factor cos q_x - cos q_y in the fluctuation momentum q (zero at (pi, pi)); near (pi, 0) the f-centered d-wave fields
equal the e-centered s-wave ones. On the zone diagonal d-wave fields are odd under x <-> y and do not couple to c_k.

Columns (content of span{e, d} plus the named fields): ed; s_e, d_e (e-centered s, d); s_f, d_f (f-centered s, d);
sd_e (e-centered s and d); NN (all four e-centered NN combinations); cDd+, cDd- (the d-wave pair-dressed hole
c^dag_{j,dn} sum_delta g_delta (c_{j up} c_{j+delta,dn} - c_{j dn} c_{j+delta,up}) = sum_delta g_delta [S^-_j c_{j+delta,dn}
-/+ n_{j,dn} c_{j+delta,up}], for both relative signs, since the sign convention of sf was not pinned down); chiQ
(z_Q, f_Q); all (every two-site composite, as in pole_fields.py).

Self-contained (content() and the chi_Q weights are copies from pole_fields.py, which imports ed2d and needs scipy).
Offsets are reduced mod 4: rectangular 4x4 clusters (L1 = (4, 0), L2 = (0, 4)) only; other clusters are skipped.

  python dev/dwave_content.py results/pole_fields/*.npz [--out FILE]
"""
import argparse
import os

import numpy as np

TYPES = ('nu', 'nd', 'sf', 'pr')
NN = [(1, 0), (-1, 0), (0, 1), (0, -1)]
WAVES = {'s': (1, 1, 1, 1), 'd': (1, 1, -1, -1), 'px': (1, -1, 0, 0), 'py': (0, 0, 1, -1)}
COLS = ('ed', 's_e', 'd_e', 's_f', 'd_f', 'sd_e', 'NN', 'cDd+', 'cDd-', 'chiQ', 'all')


def content(S, B, C, cut=1e-10):
    """Content B_U^+ S_UU^{-1} B_U of each pole in the span of the columns of C (copy of pole_fields.content)."""
    Ss = C.conj().T @ S @ C
    Bs = C.conj().T @ B
    w, V = np.linalg.eigh((Ss + Ss.conj().T) / 2)
    keep = w > cut * w.max()
    Z = V[:, keep].conj().T @ Bs
    return (np.abs(Z) ** 2 / w[keep, None]).sum(axis=0).real


def wstar(d, p):
    """Star-averaged cos(q.d) over the square-lattice star of p (copy of pole_fields.wstar)."""
    p = np.pi * np.asarray(p, dtype=float)
    star = {(sx * x, sy * y) for x, y in ((p[0], p[1]), (p[1], p[0])) for sx in (1, -1) for sy in (1, -1)}
    return float(np.mean([np.cos(np.dot(q, d)) for q in star]))


def is_4x4(r):
    s = np.asarray(r['sites'])
    return int(r['N']) == 16 and s.shape == (16, 2) and {tuple(x) for x in s} == {(i, j) for i in range(4) for j in range(4)}


def subspaces(labs, k):
    """Named field subspaces at momentum k as coefficient matrices over the stored field basis (columns = vectors)."""
    lab = [(s.split(':')[0], (int(s.split(':')[1]), int(s.split(':')[2]))) for s in labs]
    idx = {l: i for i, l in enumerate(lab)}
    n = len(lab)
    ds = sorted({d for t, d in lab if t in TYPES})

    def unit(t, d):
        if t in TYPES:
            d = (d[0] % 4, d[1] % 4)
        v = np.zeros(n, complex)
        v[idx[(t, d)]] = 1
        return v

    def wave(g, frame):
        out = []
        for t in ('nu', 'nd', 'sf'):
            if frame == 'e':
                out.append(sum(w * unit(t, d) for w, d in zip(WAVES[g], NN)))
            else:
                out.append(sum(w * np.exp(1j * np.dot(k, d)) * unit(t, (-d[0], -d[1])) for w, d in zip(WAVES[g], NN)))
        return out

    def pair_hole(sgn):
        return sum(w * np.exp(1j * np.dot(k, d)) * (unit('sf', (-d[0], -d[1])) + sgn * unit('nd', (-d[0], -d[1])))
                   for w, d in zip(WAVES['d'], NN))

    ed = [unit('c', (0, 0)), unit('d', (0, 0))]
    zQ = sum(wstar(d, (1, 1)) * (unit('nu', d) - unit('nd', d)) / 2 for d in ds)
    fQ = sum(wstar(d, (1, 1)) * unit('sf', d) for d in ds)
    every = [unit(t, d) for d in ds for t in TYPES]
    cols = lambda vs: np.array(vs).T  # noqa: E731
    return {'ed': cols(ed), 's_e': cols(ed + wave('s', 'e')), 'd_e': cols(ed + wave('d', 'e')),
            's_f': cols(ed + wave('s', 'f')), 'd_f': cols(ed + wave('d', 'f')),
            'sd_e': cols(ed + wave('s', 'e') + wave('d', 'e')),
            'NN': cols(ed + sum((wave(g, 'e') for g in WAVES), [])),
            'cDd+': cols(ed + [pair_hole(1)]), 'cDd-': cols(ed + [pair_hole(-1)]),
            'chiQ': cols(ed + [zQ, fQ]), 'all': cols(ed + every)}


def analyze(files, out=None):
    lines = [__doc__.strip().splitlines()[0], '',
             f'{"run":44s} {"x":>5s} {"k/pi":>13s} {"s":>6s} {"share":>5s} | ' + ' '.join(f'{c:>5s}' for c in COLS)]
    for fn in sorted(files):
        r = dict(np.load(fn))
        tag = os.path.basename(fn)[:44]
        if not is_4x4(r):
            lines.append(f'{tag:44s} skipped (not a rectangular 4x4 cluster)')
            continue
        x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
        for ik in r['kidx']:
            k = r['ks'][ik]
            cs = {name: content(r[f'S_{ik}'], r[f'B_{ik}'], C) for name, C in subspaces(r['labs'], k).items()}
            kk = np.mod(k / np.pi + 1, 2) - 1
            for j in range(len(r[f'pole_s_{ik}'])):
                lines.append(f'{tag:44s} {x:5.3f} ({kk[0]:+.2f},{kk[1]:+.2f}) {r[f"pole_s_{ik}"][j]:+6.2f} '
                             f'{r[f"pole_share_{ik}"][j]:5.2f} | ' + ' '.join(f'{cs[c][j]:5.2f}' for c in COLS))
    txt = '\n'.join(lines)
    print(txt)
    if out:
        with open(out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument('files', nargs='+')
    p.add_argument('--out')
    a = p.parse_args()
    analyze(a.files, a.out)
