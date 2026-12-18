"""SU(2)-adapted composite space: per offset d, charge rho_d = c_{0up} n_d and spin sigma_d = c_{0up} S^z_d + c_{0dn} S^-_d
(= (nu - nd)/2 + sf), Bloch-summed at k. Projected G_cc with exact statics for:
  su2      c, d + rho_d, sigma_d at all 15 offsets (rank 32)
  su2+q    plus the spin-3/2 remainder (= +spin+charge, rank 47)
  su2-NN   c, d + rho, sigma on the 4 NN offsets only (rank 10)
  su2-NN2  NN + NNN shells (rank 18)
  rho / sig  one channel at all offsets
Then, in the su2 space (Lowdin-orthonormalized, projected off c, d): levels, couplings to q~ and hops by channel and shell.
  STATICS=<folder> venv/bin/python composite_su2.py"""
import glob, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_util  # noqa: E402
HERE = sf_util.OUT   # outputs and caches: results/spinfermion
from ladder_proj import exact_poles, analyze_measure, XOF, tw_of, CUT  # noqa: E402

err = lambda G, Ge: np.linalg.norm(G - Ge) / np.linalg.norm(Ge)  # noqa: E731
SH = {(0, 1): 1, (1, 1): 2, (0, 2): 3, (1, 2): 4, (2, 2): 5}


def shell(o):
    a, b = sorted((min(o[0] % 4, 4 - o[0] % 4), min(o[1] % 4, 4 - o[1] % 4)))
    return SH[(a, b)]


def su2_cols(labs):
    idx = {l: i for i, l in enumerate(labs)}
    offs = sorted({tuple(int(u) for u in l.split(':')[1:]) for l in labs if l.startswith('nu:')})
    n = len(labs)
    def u(t, o):
        v = np.zeros(n); v[idx[f'{t}:{o[0]}:{o[1]}']] = 1; return v
    rho = [u('nu', o) + u('nd', o) for o in offs]
    sig = [(u('nu', o) - u('nd', o)) / 2 + u('sf', o) for o in offs]
    # spin-3/2 remainder: orthogonal (in coefficient space, per offset) to rho and sigma within span{nu, nd, sf}
    rem = [(u('nu', o) - u('nd', o)) / 2 - u('sf', o) / 2 for o in offs]
    return offs, np.array(rho).T, np.array(sig).T, np.array(rem).T


def gproj(S0, M0, C):
    S, M = C.T @ S0 @ C, C.T @ M0 @ C
    sv, U = np.linalg.eigh(S)
    keep = sv > CUT * sv.max()
    Sih = U[:, keep] / np.sqrt(sv[keep])
    ev, V = np.linalg.eigh(Sih.conj().T @ M @ Sih)
    return ev, np.abs(V.conj().T @ (Sih.conj().T @ S[:, 0])) ** 2


def comp_block(S0, M0, Y):
    """Composites Y projected off span{c, d}; Lowdin basis. Returns Omega', g (coupling of q~), Smin."""
    n = S0.shape[0]
    X = np.zeros((n, 2)); X[0, 0] = X[1, 1] = 1
    Yp = Y - X @ np.linalg.solve(X.T @ S0 @ X, X.T @ S0 @ Y)
    Sp, Mp = Yp.conj().T @ S0 @ Yp, Yp.conj().T @ M0 @ Yp
    Sxx = X.T @ S0 @ X
    qt = X @ np.array([-Sxx[0, 1] / Sxx[0, 0], 1.0])
    qt = qt / np.sqrt(np.real(qt.conj() @ S0 @ qt))
    g = qt.conj() @ M0 @ Yp
    sv, U = np.linalg.eigh(Sp)
    Sih = U @ np.diag(1 / np.sqrt(np.maximum(sv, 1e-10))) @ U.conj().T
    return Sih @ Mp @ Sih, Sih @ g.conj(), sv.min()


def main(folder):
    out = []
    for fn in sorted(glob.glob(os.path.join(folder, '*.npz'))):
        z = np.load(fn, allow_pickle=True)
        tag = os.path.basename(fn).split('_U8_')[1].replace('.npz', '')
        x, tw = XOF[tag], tw_of(fn)
        if tag == 'n6' and tw == '1.0000_1.0000':
            continue
        labs = [str(s) for s in z['labs']]
        mu = float(z['mu'])
        offs, R, Sg, Q = su2_cols(labs)
        sh = np.array([shell(o) for o in offs])
        n = len(labs)
        E2 = np.zeros((n, 2)); E2[0, 0] = E2[1, 1] = 1
        bases = {'su2': np.hstack([E2, R, Sg]), 'su2+q': np.hstack([E2, R, Sg, Q]),
                 'su2-NN': np.hstack([E2, R[:, sh == 1], Sg[:, sh == 1]]),
                 'su2-NN2': np.hstack([E2, R[:, sh <= 2], Sg[:, sh <= 2]]),
                 'rho': np.hstack([E2, R]), 'sig': np.hstack([E2, Sg])}
        for ik in z['kidx']:
            S0 = z[f'S_{ik}']
            M0 = (z[f'M1_{ik}'] + z[f'M1_{ik}'].conj().T) / 2 - mu * S0
            se, we = exact_poles(z, ik)
            ex = analyze_measure(se - mu, we)
            row = dict(x=x, tw=tw, tag=tag, ik=int(ik), k=z['ks'][ik], ex=ex, res={})
            for b, C in bases.items():
                sp, wp = gproj(S0, M0, C)
                row['res'][b] = analyze_measure(sp, wp)
            Om, g, smin = comp_block(S0, M0, np.hstack([R, Sg]))
            row.update(Om=Om, g=g, smin=smin, sh=np.concatenate([sh, sh]), ch=np.array([0] * len(offs) + [1] * len(offs)),
                       offs=offs)
            out.append(row)
        print(fn[-36:], flush=True)
    return out


if __name__ == '__main__':
    PK = os.path.join(HERE, 'composite_su2.pkl')
    rows = pickle.load(open(PK, 'rb')) if 'report' in sys.argv else main(os.environ['STATICS'])
    pickle.dump(rows, open(PK, 'wb'))
    md = np.nanmedian
    names = list(rows[0]['res'])
    L = ['G_c error (median over k) by composite basis; W15 and lam_qt of Sigma_q~ (exact | su2)', '',
         'x     tw            ' + ' '.join(f'{b:>8s}' for b in names) + ' | W15 ex/su2  lam ex/su2']
    for key in sorted(set((r['x'], r['tw']) for r in rows), key=lambda u: (eval(u[0]), u[1])):
        g = [r for r in rows if (r['x'], r['tw']) == key]
        s = f'{key[0]:5s} {key[1]}'
        for b in names:
            s += f' {md([err(r["res"][b]["Gc"], r["ex"]["Gc"]) for r in g if r["res"][b] is not None]):8.2f}'
        s += (f' | {md([r["ex"]["W15"] for r in g]):.2f}/{md([r["res"]["su2"]["W15"] for r in g]):.2f}'
              f'  {md([r["ex"]["lamq"] for r in g]):5.1f}/{md([r["res"]["su2"]["lamq"] for r in g]):5.1f}')
        L.append(s)
    L += ['', 'su2 composite block (Lowdin, from mu): mean level and share of g^2 by channel x shell; mean |hop| between shells',
          'x     ' + ' '.join(f'{c}{s}:E/g2' for c in 'rs' for s in range(1, 6))]
    for x in sorted(set(r['x'] for r in rows), key=eval):
        g = [r for r in rows if r['x'] == x]
        s = f'{x:5s}'
        for c in (0, 1):
            for shl in range(1, 6):
                E = md([np.real(np.diag(r['Om']))[(r['ch'] == c) & (r['sh'] == shl)].mean() for r in g])
                G = md([np.sum(np.abs(r['g'][(r['ch'] == c) & (r['sh'] == shl)]) ** 2) / np.sum(np.abs(r['g']) ** 2) for r in g])
                s += f' {E:+5.2f}/{G:.2f}'
        hop = lambda r, a, b: np.abs(r['Om'][np.ix_(a, b)]).max()  # noqa: E731
        s += (f' | b1^2 {md([np.sum(np.abs(r["g"]) ** 2) for r in g]):5.1f}'
              f' | max|hop| r1-r1 {md([hop(r, (r["ch"] == 0) & (r["sh"] == 1), (r["ch"] == 0) & (r["sh"] == 1)) for r in g]):.2f}'
              f' s1-s1 {md([hop(r, (r["ch"] == 1) & (r["sh"] == 1), (r["ch"] == 1) & (r["sh"] == 1)) for r in g]):.2f}'
              f' r1-s1 {md([hop(r, (r["ch"] == 0) & (r["sh"] == 1), (r["ch"] == 1) & (r["sh"] == 1)) for r in g]):.2f}'
              f' 1-2 {md([hop(r, r["sh"] == 1, r["sh"] == 2) for r in g]):.2f}'
              f' 1-3 {md([hop(r, r["sh"] == 1, r["sh"] == 3) for r in g]):.2f} | Smin {md([r["smin"] for r in g]):.1e}')
        L.append(s)
    txt = '\n'.join(L)
    print(txt)
    open(os.path.join(HERE, 'composite_su2.txt'), 'w').write(txt + '\n')
