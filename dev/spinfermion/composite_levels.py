"""Composite-space data for the phenomenology. For each statics file and k: spin composites O_q = c_{k-q} S_q (all 16 q),
projected off span{c, d}; their metric S'_qq', Liouvillian M1'_qq', coupling row to q~, and the exact electron chain
statics (a0, V^2, a1, b1^2) at every k, so that composite levels can be compared with one-particle data at k - q.
  STATICS=<folder> venv/bin/python composite_levels.py      -> composite_levels.pkl"""
import glob, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_util  # noqa: E402
HERE = sf_util.OUT   # outputs and caches: results/spinfermion
from ladder_proj import exact_poles, analyze_measure, XOF, tw_of  # noqa: E402


def build(labs, ks_p, chans):
    """Coefficient matrix C (n_fields x n_comp) and q label per composite."""
    idx = {l: i for i, l in enumerate(labs)}
    cols, qlab = [], []
    for iq, q in enumerate(ks_p):
        for ch in chans:
            v = np.zeros(len(labs), complex)
            for l, i in idx.items():
                t, dx, dy = l.split(':')
                if t == {'S': 'sf', 'Nu': 'nu', 'Nd': 'nd'}[ch]:
                    v[i] = np.exp(-1j * (q[0] * int(dx) + q[1] * int(dy)))
            if ch == 'S':
                v[0] += 1; v[1] -= 1
            if ch == 'Nd':
                v[1] += 1
            cols.append(v); qlab.append(iq)
    return np.array(cols).T, np.array(qlab)


L = 4
QS = np.array([(2 * np.pi * a / L, 2 * np.pi * b / L) for a in range(L) for b in range(L)])


def kmap(ks):
    """index of k - q for every (k, q)"""
    out = np.zeros((len(ks), len(QS)), int)
    for i, k in enumerate(ks):
        for j, q in enumerate(QS):
            d = np.mod(ks - (k - q)[None, :] + np.pi, 2 * np.pi) - np.pi
            out[i, j] = np.argmin(np.abs(d).sum(1))
            assert np.abs(d[out[i, j]]).sum() < 1e-6
    return out


def main(folder):
    rows = []
    for fn in sorted(glob.glob(os.path.join(folder, '*.npz'))):
        z = np.load(fn, allow_pickle=True)
        tag = os.path.basename(fn).split('_U8_')[1].replace('.npz', '')
        x = XOF[tag]
        labs = [str(s) for s in z['labs']]
        mu = float(z['mu'])
        ks = z['ks']
        km = kmap(ks)
        st = {}
        for ik in range(len(ks)):
            se, we = exact_poles(z, ik)
            st[ik] = analyze_measure(se - mu, we)
        C, ql = build(labs, QS, ('S',))
        X = np.zeros((len(labs), 2), complex); X[0, 0] = X[1, 1] = 1
        for ik in range(len(ks)):
            S0, M0 = z[f'S_{ik}'], (z[f'M1_{ik}'] + z[f'M1_{ik}'].conj().T) / 2
            Cq = C - X @ np.linalg.solve(X.conj().T @ S0 @ X, X.conj().T @ S0 @ C)
            Sxx = X.conj().T @ S0 @ X
            qt = X @ np.array([-Sxx[0, 1] / Sxx[0, 0], 1.0])
            qt = qt / np.sqrt(np.real(qt.conj() @ S0 @ qt))
            rows.append(dict(x=x, tag=tag, tw=tw_of(fn), ik=ik, k=ks[ik], eps=z['eps'], mu=mu, km=km[ik],
                             Sp=Cq.conj().T @ S0 @ Cq, Mp=Cq.conj().T @ M0 @ Cq - mu * (Cq.conj().T @ S0 @ Cq),
                             gp=qt.conj() @ M0 @ Cq, st=st, ex=st[ik]))
        print(fn[-40:], flush=True)
    return rows


if __name__ == '__main__':
    rows = main(os.environ['STATICS'])
    pickle.dump(rows, open(os.path.join(HERE, 'composite_levels.pkl'), 'wb'))
