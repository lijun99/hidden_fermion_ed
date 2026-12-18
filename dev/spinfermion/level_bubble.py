"""Spin-fluctuation bubble pushed down the chain: the bubble as the terminator at level n of the electron chain, with the exact
statics above it, in the appendix measure (one norm per cluster over all k and 80 log-spaced Matsubara points 0.05-20t).

Chain: G_c^-1 = z - a0 - V^2/(z - a1 - Sigma_q~), Sigma_q~ = b1^2 G_xi2, G_xi2^-1 = z - a2 - b2^2 G_xi3, ...
Level n = 1: Sigma_q~ = b1^2 P (the appendix's "bubble in Sigma_q~"); n = 2: Sigma_xi2 = b2^2 P; n = 3: Sigma_xi3 = b3^2 P.
P = unit-weight one-loop bubble at k (exact A_c x exact S, N(q, w)), constant vertex or doorway vertex, from phenom_cache.pkl.
Baselines at each level: static terminator (P = 0, the chain cut there) and the exact level n+1 cut static (one more exact
level, no bubble). a_n, b_n from a Lanczos on the exact Sigma_q~ poles (composite_su2.pkl). No fitted parameters.
Errors over all w and restricted to w < 1t. -> results/spinfermion/level_bubble.txt"""
import os
import pickle
import sys

import numpy as np
from scipy.special import wofz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_util  # noqa: E402
from analyze_cf import lanczos_measure  # noqa: E402

WG = np.geomspace(0.05, 20.0, 80)
Z = 1j * WG
LO = WG < 1.0
rows = pickle.load(open(os.path.join(sf_util.OUT, 'composite_su2.pkl'), 'rb'))
cache = pickle.load(open(os.path.join(sf_util.OUT, 'phenom_cache.pkl'), 'rb'))


def Gc(ex, Sq):
    return 1 / (Z - ex['a0'] - ex['V2'] / (Z - ex['a1'] - Sq))


V = ['const', 'door', 'loc', 'lor', 'mom', 'gau', 'sc']


def pole_fn(s, R):
    return (R[None] / (Z[:, None] - s[None])).sum(1)


res = []
for x, tw in sorted({(r['x'], r['tw']) for r in rows}, key=lambda u: (eval(u[0]), u[1])):
    acc = {}
    items = []
    for r in [r for r in rows if r['x'] == x and r['tw'] == tw]:
        q = [c for c in cache if c['x'] == x and c['tw'] == tw and np.allclose(c['k'], r['k'])]
        if q:
            items.append((r['ex'], q[0]['bub']))
    if not items:
        continue
    # controls: the constant-vertex bubble averaged over the cluster's k (spectral shape, no k structure), and per k a
    # unit Lorentzian with the bubble's centroid and rms width (no shape)
    sl = np.concatenate([bub['const'][0] for _, bub in items])
    Rl = np.concatenate([bub['const'][1] / bub['const'][1].sum() for _, bub in items]) / len(items)
    Ploc = pole_fn(sl, Rl)
    for ex, bub in items:
        a, b = lanczos_measure(ex['sq'], ex['rq'] / ex['rq'].sum())
        P = {v: pole_fn(*bub[v]) / bub[v][1].sum() for v in ('const', 'door')}
        s, R = bub['const'][0], bub['const'][1] / bub['const'][1].sum()
        m1 = (R * s).sum(); wd = np.sqrt((R * (s - m1) ** 2).sum())
        P['loc'] = Ploc
        P['lor'] = 1 / (Z - m1 + 1j * wd)
        Gx = Gc(ex, pole_fn(ex['sq'], ex['rq']))
        acc.setdefault('ex', []).append(Gx)
        for n in (1, 2, 3, 4):
            # level n terminator: Sigma_q~ = b1^2 G_xi2, G_xi2^-1 = z - a[0] - b[0]^2 G_xi3, ...; at level 1 the terminator
            # replaces G_xi2 itself, at level n it replaces G_xi(n+1) (weight b[n-2]^2 carried by the enclosing level).
            def build(T, n=n):
                S = T
                for j in range(n - 2, -1, -1):
                    S = 1 / (Z - a[j] - b[j] ** 2 * S)
                return ex['rq'].sum() * S
            # mom: unit Lorentzian with the exact centroid and width of the replaced level (a_{n+1}, b_{n+1}): statics only
            P['mom'] = 1 / (Z - a[n - 1] + 1j * b[n - 1]) if n - 1 < len(b) else np.zeros_like(Z)
            # gau / sc: Gaussian and semicircle with the same exact center and rms width (shape test)
            if n - 1 < len(b):
                A_, B_ = a[n - 1], b[n - 1]
                P['gau'] = -1j * np.sqrt(np.pi) / (np.sqrt(2) * B_) * wofz((Z - A_) / (np.sqrt(2) * B_))
                u = Z - A_
                P['sc'] = (u - np.sqrt(u - 2 * B_) * np.sqrt(u + 2 * B_)) / (2 * B_ ** 2)
            else:
                P['gau'] = P['sc'] = np.zeros_like(Z)
            for v in V:
                acc.setdefault(f'{n}:{v}', []).append(Gc(ex, build(P[v])))
            acc.setdefault(f'{n}:static', []).append(Gc(ex, build(np.zeros_like(Z))))
    if 'ex' not in acc:
        continue
    Gx = np.array(acc['ex'])
    e = {'nk': len(Gx)}
    for key, Gs in acc.items():
        if key == 'ex':
            continue
        D = np.abs(np.array(Gs) - Gx) ** 2
        e[key] = np.sqrt(D.sum() / (np.abs(Gx) ** 2).sum())
        e[key + '/lo'] = np.sqrt(D[:, LO].sum() / (np.abs(Gx[:, LO]) ** 2).sum())
    res.append(((x, tw), e))

cols = [f'{n}:{v}' for n in (1, 2, 3, 4) for v in ['static'] + V]
L = [__doc__.splitlines()[0], '', 'Level n: terminator replaces the propagator of the level below xi_n (n=1: Sigma_q~ = b1^2 P;'
     ' n=2: G_xi2 = 1/(z - a2 - b2^2 P); ...). static = P set to 0 (the chain cut);',
     'loc = constant-vertex bubble averaged over the cluster k points; lor = unit Lorentzian with the bubble centroid and rms width;',
     'mom = unit Lorentzian with the exact centroid a and width b of the replaced chain level (statics only, no bubble input);',
     'gau / sc = Gaussian / semicircle with the same exact center and rms width b.', '']
for tag, sfx in (('all w', ''), ('w < 1t', '/lo')):
    L.append(f'--- {tag}')
    L.append(f'{"x":5s} {"twist":14s} nk ' + ' '.join(f'{c:>8s}' for c in cols))
    for (x, tw), e in res:
        L.append(f'{x:5s} {tw:14s} {e["nk"]:2d} ' + ' '.join(f'{e[c + sfx]:8.3f}' for c in cols))
    A = np.array([[e[c + sfx] for c in cols] for _, e in res])
    L.append(f'{"median":23s}' + ' '.join(f'{v:8.3f}' for v in np.median(A, 0)))
    L.append(f'{"min":23s}' + ' '.join(f'{v:8.3f}' for v in A.min(0)))
    L.append(f'{"max":23s}' + ' '.join(f'{v:8.3f}' for v in A.max(0)))
    for n in (1, 2, 3, 4):
        for v in V:
            i, j = cols.index(f'{n}:{v}'), cols.index(f'{n}:static')
            L.append(f'  level {n} {v:5s}: bubble beats static cut on {(A[:, i] < A[:, j]).sum()}/{len(A)} clusters'
                     + (f'; beats the static cut one level deeper on {(A[:, i] < A[:, cols.index(f"{n + 1}:static")]).sum()}/{len(A)}'
                        if n < 4 else ''))
    L.append('')
txt = '\n'.join(L)
print(txt)
open(os.path.join(sf_util.OUT, 'level_bubble.txt'), 'w').write(txt + '\n')
