"""Offline test of the dark fermion of Imada and Suzuki [JPSJ 88, 024701 (2019), arXiv:1804.05301, Eqs. (33)-(34)]:

    d_{j sigma} = c_{j sigma} sum_delta [g_delta - alpha_delta n_{j+delta,-sigma} - beta_delta n_{j+delta,sigma}
                                         + gamma_delta n_{j+delta,sigma} n_{j+delta,-sigma}],   delta = nearest neighbors,

i.e. the electron dressed by the density and doublon occupation of a neighbor. For spin-up removal this lies in
span{c, nd_delta, nu_delta, cdb_delta} (pole_fields / closure_fields labels: nd = c_{j up} n_{j+d, dn}, nu = c_{j up}
n_{j+d, up}, cdb = c_{j up} n_{j+d, up} n_{j+d, dn}), all stored by dev/closure_fields.py. Every set below also holds
c and d, so it contains span{e, d}.

Sets (real combinations of stored fields; the Gram, M1, G and pole-overlap matrices are transformed as T^T X T):
  ed        {c, d}
  xoxs_sf   {c, d} + s-wave sums of nd, nu, sf over the four neighbors (= x_o, x_s, s_f of Appendix B; reproduces it)
  DF_s      {c, d} + s-wave sums of nd, nu, cdb (their dark fermion with delta-independent g, alpha, beta, gamma)
  DF_nn     {c, d} + nd, nu, cdb at each of the four neighbors separately (delta-dependent coefficients)
  DF_nn-g   DF_nn without cdb (no doublon term gamma)
  spin_nn   {c, d} + nu - nd and sf at each neighbor (spin dressing at the same range, same rank as DF_nn-g)
  Ido_nn    DF_nn + sf at each neighbor: the extension of Ido, Imada and Misawa [PRB 101, 075124 (2020),
            arXiv:1907.04123, Eqs. (27)-(29)], whose kappa_delta term c^dag_{j,-s} c^dag_{j+d,s} c_{j+d,-s} is the spin flip
  DF_all    {c, d} + nd, nu, cdb at every offset (density/doublon dressing at any range)
  W2        complete two-site basis (closure_fields "W2")

Usage: python dev/dark_fermion_content.py [FILES...] [--out results/dark_fermion_content.txt]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import closure_fields as cf  # noqa: E402

NN = [(1, 0), (-1, 0), (0, 1), (0, -1)]
SETS = ('ed', 'xoxs_sf', 'DF_s', 'DF_nn', 'DF_nn-g', 'spin_nn', 'Ido_nn', 'DF_all', 'W2')


def lattice(fn):
    m = re.search(r'L1_(m?\d+)_(m?\d+)_L2_(m?\d+)_(m?\d+)', os.path.basename(fn))
    v = [int(x.replace('m', '-')) for x in m.groups()]
    return np.array([[v[0], v[2]], [v[1], v[3]]], dtype=float)     # columns L1, L2


def is_nn(off, L):
    for d in NN:
        n = np.linalg.solve(L, np.subtract(off, d))
        if np.allclose(n, np.round(n), atol=1e-9):
            return True
    return False


def transforms(labs, L):
    labs = [str(x) for x in labs]
    ix = {s: i for i, s in enumerate(labs)}
    nf = len(labs)
    parsed = [(s.split(':')[0], tuple(int(v) for v in s.split(':')[1:])) for s in labs]
    nn = sorted({o for t, o in parsed if t in ('nu', 'nd', 'sf', 'cdb') and is_nn(o, L)})
    assert len(nn) == 4, nn
    allo = sorted({o for t, o in parsed if t == 'nu'})

    def col(terms):
        v = np.zeros(nf)
        for lab, w in terms:
            v[ix[lab]] += w
        return v

    lab = lambda t, o: f'{t}:{o[0]}:{o[1]}'  # noqa: E731
    base = [col([('c:0:0', 1)]), col([('d:0:0', 1)])]
    swave = lambda t: col([(lab(t, o), 1) for o in nn])  # noqa: E731
    each = lambda ts, offs: [col([(lab(t, o), 1)]) for o in offs for t in ts]  # noqa: E731
    T = {
        'ed': base,
        'xoxs_sf': base + [swave('nd'), swave('nu'), swave('sf')],
        'DF_s': base + [swave('nd'), swave('nu'), swave('cdb')],
        'DF_nn': base + each(('nd', 'nu', 'cdb'), nn),
        'DF_nn-g': base + each(('nd', 'nu'), nn),
        'spin_nn': base + [col([(lab('nu', o), 1), (lab('nd', o), -1)]) for o in nn] + each(('sf',), nn),
        'Ido_nn': base + each(('nd', 'nu', 'cdb', 'sf'), nn),
        'DF_all': base + each(('nd', 'nu', 'cdb'), allo),
    }
    T = {k: np.array(v).T for k, v in T.items()}
    W2 = cf.bases(labs)['W2']
    E = np.zeros((nf, len(W2)))
    E[W2, np.arange(len(W2))] = 1.0
    T['W2'] = E
    return T


def sub(r, ik, T):
    tr = lambda X: T.T @ X @ T  # noqa: E731
    S = tr(r[f'S_{ik}'])
    M1 = tr(r[f'M1_{ik}'])
    G = np.array([tr(g) for g in r[f'G_{ik}']])
    B = T.T @ r[f'B_{ik}']
    return S, M1, G, B


def analyze(files, out=None, cut=1e-8):
    lines = [__doc__.split('Usage')[0].rstrip(), '', f'S eigenvalue cut {cut:g} (relative).', '']
    psumm, lsumm = [], []
    seen = set()
    for fn in files:
        r = dict(np.load(fn))
        L = lattice(fn)
        mu, w0s = float(r['mu']), [float(w) for w in r['w0s']]
        N = int(r['N'])
        x = 1 - (int(r['nup']) + int(r['ndn'])) / N
        tp = float(r['tp']) if 'tp' in r else (-0.3 if 'tpm0.3' in fn else 0.0)
        name = os.path.basename(fn)
        gap = float(r['ritz_gap'])
        Ts = transforms(r['labs'], L)
        key = name.split('_k')[0] if '_k' in name else name
        ks_done = [ik for ik in r['kidx'] if f'G_{ik}' in r and (key, int(ik)) not in seen]
        seen.update((key, int(ik)) for ik in ks_done)
        if not ks_done:
            continue
        lines.append(f'== {name}  N={N} x={x:.3f} tp={tp:g} ritz_gap={gap:.3f}; ranks: '
                     + ', '.join(f'{k} {Ts[k].shape[1]}' for k in SETS))
        if gap < 0.02:
            lines.append('   (many-body gap < 0.02t: degenerate ground manifold, listed but excluded from medians)')
        lines.append(f'{"k/pi":>16s} {"s":>6s} {"share":>5s} |' + ''.join(f' {b:>8s}' for b in SETS))
        for ik in ks_done:
            k = r['ks'][ik] / np.pi
            cs, neq = {}, {}
            chT = cf.chain_T(r, ik)
            for b in SETS:
                S, M1, G, B = sub(r, ik, Ts[b])
                cs[b] = cf.content(S, B, list(range(S.shape[0])))
                neq[b] = [int(np.searchsorted(cf.krylov_content(*chT, s0 + 0.0), c)) + 1
                          for s0, c in zip(r[f'pole_s_{ik}'], cs[b])]
                for iw, w0 in enumerate(w0s):
                    lc, _, _ = cf.lam_c(r, ik, w0)
                    m = cf.closure(S, M1, G[iw], 1j * w0 + mu, mu, w0, list(range(S.shape[0])), cut)
                    kr = cf.lam_krylov(*chT, m['rank'], w0)
                    lsumm.append(dict(run=name, x=x, tp=tp, N=N, ok=gap >= 0.02, w0=w0, ik=int(ik), b=b,
                                      prop=m['prop'] / lc, near=m['near'] / lc, chain=kr / lc, rank=m['rank']))
            for j in range(len(r[f'pole_s_{ik}'])):
                sh = float(r[f'pole_share_{ik}'][j])
                if f'pole_resid_{ik}' in r and float(r[f'pole_resid_{ik}'][j]) > 1e-6:
                    lines.append(f'  ({k[0]:+.2f},{k[1]:+.2f})  {r[f"pole_s_{ik}"][j]:+6.2f} {sh:5.2f} | '
                                 f'skipped: Lanczos residual {float(r[f"pole_resid_{ik}"][j]):.1e}')
                    continue
                lines.append(f'  ({k[0]:+.2f},{k[1]:+.2f})  {r[f"pole_s_{ik}"][j]:+6.2f} {sh:5.2f} |'
                             + ''.join(f' {cs[b][j]:8.3f}' for b in SETS))
                psumm.append(dict(run=name, x=x, tp=tp, N=N, ok=gap >= 0.02, share=sh, k=tuple(k),
                                  s=float(r[f'pole_s_{ik}'][j]), **{b: cs[b][j] for b in SETS},
                                  **{'n_' + b: neq[b][j] for b in SETS}))
        lines.append('')
    runs = list(dict.fromkeys(s['run'] for s in psumm))
    lines.append('Pole content, median over poles (dominant: share >= 0.4; weak: < 0.4); n_eq: length of the electron '
                 'chain with the same content:')
    lines.append(f'{"run":44s} {"x":>5s} {"tp":>4s} {"kind":8s} {"n":>3s} |' + ''.join(f' {b:>8s}' for b in SETS))
    for run in runs:
        for lab, sel in (('dominant', lambda s: s['share'] >= 0.4), ('weak', lambda s: s['share'] < 0.4)):
            ss = [s for s in psumm if s['run'] == run and sel(s) and s['ok']]
            if ss:
                lines.append(f'{run[:44]:44s} {ss[0]["x"]:5.3f} {ss[0]["tp"]:4.1f} {lab:8s} {len(ss):3d} |'
                             + ''.join(f' {np.median([s[b] for s in ss]):8.3f}' for b in SETS))
                lines.append(f'{"":44s} {"":5s} {"":4s} {"  n_eq":8s} {"":3s} |'
                             + ''.join(f' {int(np.median([s["n_" + b] for s in ss])):8d}' for b in SETS))
    lines.append('')
    lines.append('Closure lam_n/lam_c, median over the computed k: prop / electron chain at the same rank [near], by w0:')
    for run in runs:
        for w0 in sorted({s['w0'] for s in lsumm if s['run'] == run}):
            ss = [s for s in lsumm if s['run'] == run and s['w0'] == w0 and s['ok']]
            if not ss:
                continue
            row = f'{run[:44]:44s} x={ss[0]["x"]:.3f} w0={w0:g} |'
            for b in SETS:
                v = [s for s in ss if s['b'] == b]
                row += (f' {b} {np.median([s["prop"] for s in v]):.2f}/{np.median([s["chain"] for s in v]):.2f}'
                        f' [{np.median([s["near"] for s in v]):.2f}]')
            lines.append(row)
    txt = '\n'.join(lines)
    print(txt)
    if out:
        with open(out, 'w') as fh:
            fh.write(txt + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='*')
    p.add_argument('--out')
    a = p.parse_args()
    root = os.path.join(os.path.dirname(HERE), 'results')
    files = a.files or (sorted(glob.glob(os.path.join(root, 'closure_fields', '*.npz')))
                        + sorted(glob.glob(os.path.join(root, 'closure_fields_sym', '*.npz'))))
    analyze(files, a.out)


if __name__ == '__main__':
    main()
