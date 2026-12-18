"""Content of phi (pole operator of Sigma_q~, pole_fields/fields_sym --phi) and of the Sigma_c poles at the same k, with the
momentum-transfer profile of the electron x spin and electron x charge composites (rectangular 4x4 only).

Rows per pole: kind (sigc / phi), position s (from mu), residue R (g^2 for phi), checks for phi [(l_1|phi), g^2 from (l_2|phi),
Q_2 K Q_2 residual]. Content: span{e,d}; +z_Q, f_Q (every p of the Q star); spin, charge, spin+charge, all two-site (W);
W + KW (three-site [H, O]). q profile: content of {e,d} + {z_p, f_p} (spin) or {r_p} (charge) for the p of one star, minus
the {e,d} content, and cumulative from Q outward. Stars: Q, (1,1/2), (1/2,1/2), (1,0), (1/2,0), 0 (units of pi; the 0 star
holds the global S_tot c, i.e. the split electron).
  python dev/analyze_phi.py results/phi_fields/*.npz [--out FILE]
"""
import argparse
import os

import numpy as np

STARS = [(1, 1), (1, 0.5), (0.5, 0.5), (1, 0), (0.5, 0), (0, 0)]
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

    def unit(*ks, w=None):
        u = np.zeros(n, complex)
        for k, c in zip(ks, w or [1] * len(ks)):
            u[idx[k]] += c
        return u
    ed = [unit(('c', (0, 0))), unit(('d', (0, 0)))]

    def spin(p):
        z, f = np.zeros(n, complex), np.zeros(n, complex)
        for d in ds:
            ph = np.exp(1j * np.pi * np.dot(p, d))
            z += ph * (unit(('nu', d)) - unit(('nd', d))) / 2
            f += ph * unit(('sf', d))
        return [z, f]

    def charge(p):
        return [sum(np.exp(1j * np.pi * np.dot(p, d)) * (unit(('nu', d)) + unit(('nd', d))) / 2 for d in ds)]
    sp_all = [unit(('nu', d)) - unit(('nd', d)) for d in ds] + [unit(('sf', d)) for d in ds]
    ch_all = [unit(('nu', d)) + unit(('nd', d)) for d in ds]
    pr_all = [unit(('pr', d)) for d in ds if ('pr', d) in idx]
    W = ed + sp_all + ch_all + pr_all
    out = {'ed': ed, 'chiQ': ed + [v for p in star((1, 1)) for v in spin(p)], 'spin': ed + sp_all, 'charge': ed + ch_all,
           'spin+charge': ed + sp_all + ch_all, 'W': W}
    kw = [unit(l) for l in lab if l[0] == 'kw']
    if kw:
        out['W+KW'] = W + kw
    cs, cc = list(ed), list(ed)
    for name, P in zip(NAMES, STARS):
        vs = [v for p in star(P) for v in spin(p)]
        vc = [v for p in star(P) for v in charge(p)]
        cs, cc = cs + vs, cc + vc
        out['s1:' + name], out['sc:' + name] = ed + vs, list(cs)
        out['c1:' + name], out['cc:' + name] = ed + vc, list(cc)
    return {k: np.array(v).T for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    L = []
    for fn in sorted(a.files):
        r = dict(np.load(fn))
        bs = bases(r['labs'])
        x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
        for ik in r['kidx']:
            S, B = r[f'S_{ik}'], r[f'B_{ik}']
            c = {k: content(S, B, C) for k, C in bs.items()}
            k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            kinds = r.get(f'pole_kind_{ik}', np.array(['sigc'] * len(r[f'pole_s_{ik}'])))
            L.append(f'== {os.path.basename(fn)}  x={x:.3f}  k=({k[0]:+.2f},{k[1]:+.2f})pi')
            for j, kind in enumerate(kinds):
                q = c['ed'][j]
                chk = '' if kind != 'phi' else (f'  [(l1|phi) {r[f"pole_ovl1_{ik}"][j]:.0e}, g2 chk {r[f"pole_g2chk_{ik}"][j]:.3f}, '
                                                f'resid {r[f"pole_resid_{ik}"][j]:.0e}]')
                L.append(f'  {kind:4s} s={r[f"pole_s_{ik}"][j]:+.3f} R={r[f"pole_R_{ik}"][j]:.3f}{chk}')
                L.append('    content: ' + '  '.join(f'{n} {c[n][j]:.3f}' for n in ('ed', 'chiQ', 'spin', 'charge', 'spin+charge', 'W')
                                                     + (('W+KW',) if 'W+KW' in c else ())))
                for tag, one, cum in (('spin  ', 's1:', 'sc:'), ('charge', 'c1:', 'cc:')):
                    L.append(f'    {tag} q star alone: ' + ' '.join(f'{n} {c[one + n][j] - q:.3f}' for n in NAMES))
                    L.append(f'    {tag} cumulative:   ' + ' '.join(f'{n} {c[cum + n][j]:.3f}' for n in NAMES))
    txt = '\n'.join(L)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
