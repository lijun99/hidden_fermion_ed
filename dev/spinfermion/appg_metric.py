"""Recompute the composite-closure errors of the spin-fermion draft in App. G's measure:
err = sqrt(sum_k sum_w |G - G_ex|^2 / sum_k sum_w |G_ex|^2), w = geomspace(0.05, 20, 80), one value per cluster (x, twist).
Bases from composite_su2.pkl (exact statics projection); electron chain cut at the same rank for comparison."""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_util  # noqa: E402
from analyze_cf import lanczos_measure  # noqa: E402
WG = np.geomspace(0.05, 20.0, 80)
rows = pickle.load(open(os.path.join(sf_util.OUT, 'composite_su2.pkl'), 'rb'))

def G(m, w=WG):
    Sq = (m['rq'][None] / (1j*w[:, None] - m['sq'][None])).sum(1)
    return 1/(1j*w - m['a0'] - m['V2']/(1j*w - m['a1'] - Sq))

def chain_cut(m, n):
    """electron chain cut at rank n: c, q~, then n-2 levels of Sigma_q~'s chain."""
    a, b = lanczos_measure(m['sq'], m['rq']/m['rq'].sum())
    L = min(n - 2, len(a))
    T = np.diag(a[:L]) + np.diag(b[:L-1], 1) + np.diag(b[:L-1], -1)
    e, v = np.linalg.eigh(T)
    return dict(m, sq=e, rq=m['rq'].sum()*v[0]**2)

RANK = {'su2': 32, 'su2-NN': 10, 'su2-NN2': 18, 'rho': 17, 'sig': 17, 'su2+q': 47}
res = {}
for x, tw in sorted({(r['x'], r['tw']) for r in rows}, key=lambda u: (eval(u[0]), u[1])):
    g = [r for r in rows if r['x'] == x and r['tw'] == tw]
    Gx = np.array([G(r['ex']) for r in g]); nG = (np.abs(Gx)**2).sum()
    e = {}
    for b in ('su2', 'su2-NN', 'su2-NN2', 'rho', 'sig'):
        Gp = np.array([G(r['res'][b]) for r in g])
        e[b] = np.sqrt((np.abs(Gp - Gx)**2).sum()/nG)
        Gc = np.array([G(chain_cut(r['ex'], RANK[b])) for r in g])
        e[b + '/chain'] = np.sqrt((np.abs(Gc - Gx)**2).sum()/nG)
    e['static q~'] = np.sqrt((np.abs(np.array([G(dict(r['ex'], sq=np.array([0.0]), rq=np.array([0.0]))) for r in g]) - Gx)**2).sum()/nG)
    e['nk'] = len(g)
    res[(x, tw)] = e
cols = ['su2', 'su2/chain', 'su2-NN', 'su2-NN/chain', 'su2-NN2', 'su2-NN2/chain', 'rho', 'sig', 'static q~']
L = [__doc__.splitlines()[0], '', f'{"x":5s} {"twist":14s} nk ' + ' '.join(f'{c:>13s}' for c in cols)]
for (x, tw), e in res.items():
    L.append(f'{x:5s} {tw:14s} {e["nk"]:2d} ' + ' '.join(f'{e[c]:13.3f}' for c in cols))
a = np.array([[e[c] for c in cols] for e in res.values()])
L.append(f'{"range":23s}' + ' '.join(f'{lo:6.2f}-{hi:<6.2f}' for lo, hi in zip(a.min(0), a.max(0))))
txt = '\n'.join(L); print(txt); open(os.path.join(sf_util.OUT, 'appg_metric.txt'), 'w').write(txt + '\n')

# Sum-rule bubbles on the same clusters (phenom_cache.pkl from phenom_sigma_qt.py; constant-vertex bubble of the exact A_c
# with the exact S, N(q, w), unit weight): chi on the electron, Sigma_c = V^2 Pi; chi in Sigma_q~ = b_1^2 Pi.
CP = os.path.join(sf_util.OUT, 'phenom_cache.pkl')
if os.path.exists(CP):
    cache = pickle.load(open(CP, 'rb'))
    Z = 1j * WG
    L = ['', 'sum-rule bubble (exact line), same measure; clusters with cached bubbles only',
         f'{"x":5s} {"twist":14s} nk   bubble on c   bubble in Sigma_q~   static q~']
    B = []
    for (x, tw) in res:
        Gx, GA, GB, Gs = [], [], [], []
        for r in [r for r in rows if r['x'] == x and r['tw'] == tw]:
            q = [c for c in cache if c['x'] == x and c['tw'] == tw and np.allclose(c['k'], r['k'])]
            if not q:
                continue
            ex = r['ex']; s, R = q[0]['bub']['const']
            P = (R[None] / (Z[:, None] - s[None])).sum(1)
            Gx.append(G(ex))
            GA.append(1 / (Z - ex['a0'] - ex['V2'] * P))
            GB.append(1 / (Z - ex['a0'] - ex['V2'] / (Z - ex['a1'] - ex['b12'] * P)))
            Gs.append(1 / (Z - ex['a0'] - ex['V2'] / (Z - ex['a1'])))
        if not Gx:
            continue
        Gx = np.array(Gx); nG = (np.abs(Gx) ** 2).sum()
        e = [np.sqrt((np.abs(np.array(X) - Gx) ** 2).sum() / nG) for X in (GA, GB, Gs)]
        B.append(e)
        L.append(f'{x:5s} {tw:14s} {len(Gx):2d} ' + ''.join(f'{v:14.3f}' for v in e))
    B = np.array(B)
    L.append(f'range ({len(B)} clusters): ' + '  '.join(f'{lo:.2f}-{hi:.2f}' for lo, hi in zip(B.min(0), B.max(0))))
    txt = '\n'.join(L); print(txt)
    open(os.path.join(sf_util.OUT, 'appg_metric.txt'), 'a').write(txt + '\n')
