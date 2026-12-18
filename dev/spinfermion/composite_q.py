"""SU(2) composites in the q basis: X^c_q = sum_d e^{-iq.d} X^c_d (c = rho, sigma; d = 0 dropped, it lies in span{c, d}),
projected off span{c, d}, with exact S', M1' (from mu) and coupling of q~. Diagnostics of what the q mixing needs:
  exact      full block (= su2 projection)
  diag       q-diagonal and channel-diagonal: exact norms N_q, levels E_q, couplings |g_q|^2 / N_q, no mixing
  qdiag      q-diagonal, channels mixed at equal q
  metric     exact metric S' kept, M1' replaced by its 'diagonal-level' form (S'^1/2 E S'^1/2): mixing from overlaps only
  liouv      metric replaced by its diagonal, exact M1': mixing from the Liouvillian only
Also: do N_q, E_q follow S(q) (from N_q at the q-independent hole factor) and eps(k - q)?
  STATICS=<folder> venv/bin/python composite_q.py"""
import glob, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_util  # noqa: E402
HERE = sf_util.OUT   # outputs and caches: results/spinfermion
from ladder_proj import exact_poles, analyze_measure, XOF, tw_of  # noqa: E402
from composite_su2 import su2_cols  # noqa: E402
from composite_levels import kmap, QS  # noqa: E402

err = lambda G, Ge: np.linalg.norm(G - Ge) / np.linalg.norm(Ge)  # noqa: E731


def msqrt(A):
    e, U = np.linalg.eigh(A)
    return (U * np.sqrt(np.maximum(e, 0))) @ U.conj().T


def gcc(S0, M0, T):
    """projected G_cc poles for the basis T (columns), via the metric eigen-cut"""
    S, M = T.conj().T @ S0 @ T, T.conj().T @ M0 @ T
    return poles(S, M, 0)


def poles(S, M, i0):
    sv, U = np.linalg.eigh(S)
    keep = sv > 1e-8 * sv.max()
    Sih = U[:, keep] / np.sqrt(sv[keep])
    ev, V = np.linalg.eigh(Sih.conj().T @ M @ Sih)
    return ev, np.abs(V.conj().T @ (Sih.conj().T @ S[:, i0])) ** 2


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
        offs, R, Sg, _ = su2_cols(labs)
        ph = np.exp(-1j * np.array(offs) @ QS.T)                     # (n_off, n_q)
        Y = np.hstack([R @ ph, Sg @ ph])                             # rho_q, sigma_q
        ch = np.array([0] * len(QS) + [1] * len(QS)); qi = np.concatenate([np.arange(len(QS))] * 2)
        n = len(labs)
        X = np.zeros((n, 2)); X[0, 0] = X[1, 1] = 1
        km = kmap(z['ks'])
        for ik in z['kidx']:
            S0 = z[f'S_{ik}']
            M0 = (z[f'M1_{ik}'] + z[f'M1_{ik}'].conj().T) / 2 - mu * S0
            se, we = exact_poles(z, ik)
            ex = analyze_measure(se - mu, we)
            Yp = Y - X @ np.linalg.solve(X.T @ S0 @ X, X.T @ S0 @ Y)
            T = np.hstack([X, Yp])
            S, M = T.conj().T @ S0 @ T, T.conj().T @ M0 @ T
            row = dict(x=x, tw=tw, tag=tag, ik=int(ik), k=z['ks'][ik], ex=ex, eps=z['eps'] - mu, km=km[ik], ch=ch, qi=qi,
                       S=S, M=M, res={})
            nc = S.shape[0]
            N = np.real(np.diag(S))[2:]
            ok = np.concatenate([[True, True], N > 1e-6 * N.max()])
            Sd, Md = S[np.ix_(ok, ok)], M[np.ix_(ok, ok)]
            chk, qik = ch[ok[2:]], qi[ok[2:]]
            m = len(chk)
            blk = np.ones((m + 2, m + 2), bool)
            masks = {'diag': np.eye(m, dtype=bool), 'qdiag': qik[:, None] == qik[None, :]}
            row['res']['exact'] = analyze_measure(*poles(Sd, Md, 0))
            for nm, mk in masks.items():
                b = blk.copy(); b[2:, 2:] = mk
                row['res'][nm] = analyze_measure(*poles(Sd * b, Md * b, 0))
            # metric only: S' exact, M' -> D^1/2 S'... levels E_q on the normalized basis, M = S'^{1/2} E S'^{1/2}
            Nk = np.real(np.diag(Sd))[2:]
            E = np.real(np.diag(Md))[2:] / Nk
            Sh = msqrt(Sd[2:, 2:])
            Mm = Md.copy(); Mm[2:, 2:] = Sh @ np.diag(E) @ Sh
            row['res']['metric'] = analyze_measure(*poles(Sd, Mm, 0))
            Sl = Sd.copy(); Sl[2:, 2:] = np.diag(Nk)
            row['res']['liouv'] = analyze_measure(*poles(Sl, Md, 0))
            row.update(N=N, E=np.real(np.diag(M))[2:] / np.maximum(N, 1e-12), g2=np.abs(M[1, 2:] - S[1, 0] / S[0, 0] * M[0, 2:]) ** 2 / np.maximum(N, 1e-12))
            out.append(row)
        print(fn[-36:], flush=True)
    return out


if __name__ == '__main__':
    PK = os.path.join(HERE, 'composite_q.pkl')
    rows = pickle.load(open(PK, 'rb')) if 'report' in sys.argv else main(os.environ['STATICS'])
    pickle.dump(rows, open(PK, 'wb'))
    md = np.nanmedian
    names = ['exact', 'diag', 'qdiag', 'metric', 'liouv']
    L = ['G_c error by mixing variant (median over k); b1^2 ratio in brackets', '',
         'x     tw            ' + ' '.join(f'{b:>13s}' for b in names)]
    for key in sorted(set((r['x'], r['tw']) for r in rows), key=lambda u: (eval(u[0]), u[1])):
        g = [r for r in rows if (r['x'], r['tw']) == key]
        s = f'{key[0]:5s} {key[1]}'
        for b in names:
            P = [(r['res'][b], r['ex']) for r in g if r['res'][b] is not None]
            s += f' {md([err(p["Gc"], e["Gc"]) for p, e in P]):6.2f}({md([p["b12"] / e["b12"] for p, e in P]):4.2f})'
        L.append(s)
    txt = '\n'.join(L)
    print(txt)
    open(os.path.join(HERE, 'composite_q.txt'), 'w').write(txt + '\n')
