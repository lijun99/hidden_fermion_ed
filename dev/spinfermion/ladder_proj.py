"""Ladder step 2: Mori projection of the electron onto {c, d, electron x boson composites} with exact statics, 16-site.

The composites c_j x (n_up, n_dn, S^-, pair)_m, summed over j with the Bloch phase of k, span {c_{k-q} n_q, c_{k-q} S_q, pairs}
for every q whose offsets m - j are included: the space of the one-loop bubble (T1). The projection keeps the exact metric
S = <{a, b^+}> and Liouvillian M1 = <{[a, H], b^+}> of this space (stored by dev/closure_fields.py: results/closure_fields
all 15 offsets, results/closure_nn the 4 nearest-neighbor offsets, all k), so the composites MIX through the exact M1 (the
static ladder kernel), but they have no decay of their own. One loop is the opposite: exact decay of each composite, no mixing.
Projected G_cc(z) = <u_c|(z - Omega)^{-1}|u_c>, Omega = S^{-1/2} M1 S^{-1/2}. Its continued fraction gives Sigma_q~^proj
(chain level 2), compared with the exact Sigma_q~ from the stored electron chains, with the electron's own chain cut at the
same rank, and with the T1 bubble at the same points (phenom_cache.pkl).

  [STATICS=results/statics_fields] python dev/spinfermion/ladder_proj.py      (from the repository root)
"""
import glob
import os
import pickle
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal

import sf_util  # noqa: E402  (paths, results/spinfermion)
ROOT = sf_util.REPO
from analyze_cf import lanczos_measure  # noqa: E402
from sf_util import level_poles  # noqa: E402
from sf_util import mu0  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_util  # noqa: E402
HERE = sf_util.OUT   # outputs and caches: results/spinfermion
SUF = '_statics' if os.environ.get('STATICS') else ''
OUT = os.path.join(HERE, f'ladder_proj{SUF}.txt')
PK = os.path.join(HERE, f'ladder_proj{SUF}.pkl')
CUT = 1e-8
W0 = 0.3
WN = np.geomspace(0.05, 6.0, 60)
XOF = {'n8': '0', 'n7': '1/8', 'n7_6': '3/16', 'n6_7': '3/16', 'n6': '1/4', 'n5': '3/8', 'n8_7': '1/16', 'n7_8': '1/16'}


def exact_poles(z, ik):
    s, w = [], []
    for side in 'mp':
        al, be, n2 = z[f'al_{side}_{ik}'], z[f'be_{side}_{ik}'], float(z[f'n2_{side}_{ik}'])
        e, v = eigh_tridiagonal(al, be)
        s.append(e), w.append(n2 * v[0] ** 2)
    s, w = np.concatenate(s), np.concatenate(w)
    k = w > 1e-12
    return s[k], w[k]


def proj_poles(S, M1, idx):
    S, M1 = S[np.ix_(idx, idx)], M1[np.ix_(idx, idx)]
    M1 = (M1 + M1.conj().T) / 2
    sv, U = np.linalg.eigh(S)
    keep = sv > CUT * sv.max()
    Sih = U[:, keep] / np.sqrt(sv[keep])
    Om = Sih.conj().T @ M1 @ Sih
    uc = Sih.conj().T @ S[:, 0]
    ev, V = np.linalg.eigh(Om)
    w = np.abs(V.conj().T @ uc) ** 2
    return ev, w, int(keep.sum())


def chain_cut(s, w, n):
    a, b = lanczos_measure(s, w)
    T = np.diag(a[:n]) + np.diag(b[:n - 1], 1) + np.diag(b[:n - 1], -1)
    e, v = np.linalg.eigh(T)
    return e, w.sum() * v[0] ** 2


def sig_iw(s, R, w):
    return (R[None, :] / (1j * w[:, None] - s[None, :])).sum(1)


def analyze_measure(s, w):
    """s from mu. Returns chain statics and Sigma_qt poles."""
    a, b = lanczos_measure(s, w / w.sum())
    if len(b) < 2:
        return None
    out = dict(a0=a[0], V2=b[0] ** 2, a1=a[1], b12=b[1] ** 2, a2=a[2] if len(a) > 2 else np.nan)
    if len(b) >= 3:
        sq, rq = level_poles(a, b, 2)
    else:
        sq, rq = np.array([a[2]]), np.array([b[1] ** 2])
    tot = rq.sum()
    out.update(sq=sq, rq=rq, cen=(rq * sq).sum() / tot, W15=rq[np.abs(sq) < 1.5].sum() / tot,
               W05=rq[np.abs(sq) < 0.5].sum() / tot, lamq=(rq / (sq ** 2 + W0 ** 2)).sum())
    Sq = sig_iw(sq, rq, WN)
    out['Gc'] = 1 / (1j * WN - out['a0'] - out['V2'] / (1j * WN - out['a1'] - Sq))
    out['lamc'] = -(out['V2'] / (1j * W0 - out['a1'] - sig_iw(sq, rq, np.array([W0])))).imag[0] / W0
    return out


def basis_sets(labs):
    t = [s.split(':')[0] for s in labs]
    off = [tuple(int(u) for u in s.split(':')[1:]) for s in labs]
    pick = lambda types: [0, 1] + [i for i, x in enumerate(t) if x in types]  # noqa: E731
    B = {'c,d': [0, 1], '+spin': pick({'sf'}), '+charge': pick({'nu', 'nd'}), '+spin+charge': pick({'sf', 'nu', 'nd'}),
         'W': pick({'sf', 'nu', 'nd', 'pr'})}
    if 'dsf' in t:
        B['W2'] = pick({'sf', 'nu', 'nd', 'pr', 'dnu', 'dnd', 'cdb', 'ddb', 'dsf', 'dpr'})
    elif 'cdb' in t:
        B['W+cdb'] = pick({'sf', 'nu', 'nd', 'pr', 'cdb'})
    if 'kw' in t:
        B['W+KW'] = pick({'sf', 'nu', 'nd', 'pr', 'kw'})
    return B


def tw_of(fn):
    for tw in ('0.3333_0.3333', '0.3333_1.0000', '1.0000_1.0000'):
        if f'tw{tw}' in fn:
            return tw
    return None


def main():
    cache = pickle.load(open(os.path.join(HERE, 'phenom_cache.pkl'), 'rb'))
    if os.environ.get('STATICS'):                                      # full statics run (fields_sym.py statics)
        files = sorted(glob.glob(os.path.join(os.environ['STATICS'], '*.npz')))
    else:
        files = sorted(glob.glob(os.path.join(ROOT, 'results', 'closure_nn/*tw*.npz'))) + \
            sorted(glob.glob(os.path.join(ROOT, 'results', 'closure_fields/*.npz')))
    rows = []
    for fn in files:
        z = np.load(fn, allow_pickle=True)
        tag = os.path.basename(fn).split('_U8_')[1].split('_k')[0].replace('.npz', '')
        x = XOF.get(tag)
        if x is None or x == '0':
            continue
        kind = 'nn' if 'closure_nn' in fn else ('st' + tag[1:] if os.environ.get('STATICS') else 'all')
        tw = tw_of(fn)
        mu = float(z['mu'])
        n = (int(z['nup']) + int(z['ndn'])) / int(z['N']) if 'nup' in z.files else 1 - float(eval(x))
        m0 = mu0(n, float(z['tp']))
        labs = [str(s) for s in z['labs']]
        B = basis_sets(labs)
        for ik in z['kidx']:
            if f'S_{ik}' not in z.files:
                continue
            S, M1 = z[f'S_{ik}'], z[f'M1_{ik}']
            se, we = exact_poles(z, ik)
            ex = analyze_measure(se - mu, we)
            kf = np.abs(np.mod(z['ks'][ik] + np.pi, 2 * np.pi) - np.pi)
            row = dict(x=x, tw=tw, kind=kind, ik=int(ik), k=z['ks'][ik], d=float(z['eps'][ik]) - m0,
                       ang=float(np.degrees(np.arctan2(min(kf), max(kf)))), ex=ex, Scc=float(S[0, 0].real), res={})
            for name, idx in B.items():
                sp, wp, rank = proj_poles(S, M1, idx)
                pr = analyze_measure(sp - mu, wp)
                sc, wc = chain_cut(se - mu, we, rank)
                ch = analyze_measure(sc, wc)
                row['res'][name] = (rank, pr, ch, wp.sum())
            # T1 bubble at the same point, if cached
            for q in cache:
                if q['x'] == x and q['tw'] == tw and np.allclose(q['k'], z['ks'][ik]):
                    Sq = q['b12'] * (lambda s_, R_: sig_iw(s_, R_, WN))(*q['bub']['door'])
                    s_, R_ = q['bub']['door']
                    row['bub'] = dict(W15=R_[np.abs(s_) < 1.5].sum(), lamq=q['b12'] * (R_ / (s_ ** 2 + W0 ** 2)).sum(),
                                      cen=(R_ * s_).sum(), Gc=1 / (1j * WN - q['a0'] - q['V2'] / (1j * WN - q['a1'] - Sq)))
            rows.append(row)
    pickle.dump(rows, open(PK, 'wb'))
    return rows


def err(G, Gex):
    return np.linalg.norm(G - Gex) / np.linalg.norm(Gex)


def report(rows):
    L = [__doc__.strip().splitlines()[0], '',
         'Per basis: rank | Sigma_qt centroid, W(1.5t)/b1^2, lambda_qt(0.3t) | G_c(iw) error, lambda_c | b1^2 proj/exact, a2 proj-exact.',
         'chain@rank = electron chain cut at the same rank (optimal basis of that size). Medians over k.', '']
    md = lambda v: np.nanmedian(v)  # noqa: E731
    keys = sorted(set((r['kind'], r['x'], r['tw']) for r in rows), key=lambda u: (u[0], eval(u[1]), u[2]))
    for kind, x, tw in keys:
        sel = [r for r in rows if (r['kind'], r['x'], r['tw']) == (kind, x, tw)]
        for gname, gf in (('all k', lambda r: True), ('FS antinode', lambda r: abs(r['d']) < 0.5 and r['ang'] < 15),
                          ('FS off-AN', lambda r: abs(r['d']) < 0.5 and r['ang'] >= 15)):
            g = [r for r in sel if gf(r)]
            if not g:
                continue
            L.append(f'== {kind:3s} x={x:5s} tw {tw} {gname} (n={len(g)}, S_cc {md([r["Scc"] for r in g]):.3f}):  exact cen '
                     f'{md([r["ex"]["cen"] for r in g]):+.2f} W15 {md([r["ex"]["W15"] for r in g]):.2f} lam_qt '
                     f'{md([r["ex"]["lamq"] for r in g]):5.1f} lam_c {md([r["ex"]["lamc"] for r in g]):.2f}')
            bb = [r for r in g if 'bub' in r]
            if bb:
                L.append(f'     T1 bubble    cen {md([r["bub"]["cen"] for r in bb]):+.2f} W15 {md([r["bub"]["W15"] for r in bb]):.2f}'
                         f' lam_qt {md([r["bub"]["lamq"] for r in bb]):5.1f} | G err '
                         f'{md([err(r["bub"]["Gc"], r["ex"]["Gc"]) for r in bb]):.2f}  (n={len(bb)})')
            for name in g[0]['res']:
                rank = int(md([r['res'][name][0] for r in g]))
                for lab, j in (('proj', 1), ('chain@rank', 2)):
                    ok = [r for r in g if r['res'][name][j] is not None]
                    if not ok:
                        L.append(f'     {name:13s} {lab:10s} rank {rank:3d} | (chain too short)')
                        continue
                    P = [r['res'][name][j] for r in ok]
                    E = [r['ex'] for r in ok]
                    s = (f'     {name:13s} {lab:10s} rank {rank:3d} | cen {md([p["cen"] for p in P]):+.2f} W15 '
                         f'{md([p["W15"] for p in P]):.2f} lam_qt {md([p["lamq"] for p in P]):5.1f} | G err '
                         f'{md([err(p["Gc"], e["Gc"]) for p, e in zip(P, E)]):.2f} lam_c {md([p["lamc"] for p in P]):.2f}')
                    if j == 1:
                        s += (f' | b1^2 ratio {md([p["b12"] / e["b12"] for p, e in zip(P, E)]):.3f} a2 diff '
                              f'{md([p["a2"] - e["a2"] for p, e in zip(P, E)]):+.3f}')
                    L.append(s)
        L.append('')
    return '\n'.join(L)


if __name__ == '__main__':
    rows = pickle.load(open(PK, 'rb')) if (len(sys.argv) > 1 and sys.argv[1] == 'report') else main()
    txt = report(rows)
    print(txt)
    open(OUT, 'w').write(txt + '\n')
