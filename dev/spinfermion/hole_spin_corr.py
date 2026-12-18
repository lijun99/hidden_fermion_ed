"""Spin correlations around a hole vs bulk on the 10-site cluster: C(d, d') = <S_d.S_d'> and
C_h(d, d') = <h_0 S_d.S_d'> / <h_0>, h_0 = (1 - n_0up)(1 - n_0dn), for pairs (d, d') near the hole."""
import os, sys, numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'decouple_check.py')).read()
head = src.split('# ---------------------------------------------------------------- fields as strings')[0]
nu = int(sys.argv[1]); nd = int(sys.argv[2])
sys.argv = ['x', '--nup', str(nu), '--ndn', str(nd)]
ns = {'__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'decouple_check.py')}
exec(head, ns)
psi, mode, site_of, R, NS = ns['psi'], ns['mode'], ns['site_of'], ns['R'], ns['NS']
apply_string, inner = ns['apply_string'], ns['inner']


def ev(T):
    return sum(c * inner(psi, apply_string(o, psi)) for c, o in T).real


def SS(a, b):
    au, ad, bu, bd = mode(a, 0), mode(a, 1), mode(b, 0), mode(b, 1)
    nz = lambda m: ((m, 1), (m, 0))  # noqa: E731
    T = [(0.25, nz(au) + nz(bu)), (-0.25, nz(au) + nz(bd)), (-0.25, nz(ad) + nz(bu)), (0.25, nz(ad) + nz(bd))]
    T += [(0.5, ((au, 1), (ad, 0), (bd, 1), (bu, 0))), (0.5, ((ad, 1), (au, 0), (bu, 1), (bd, 0)))]
    return T


def hole(T):
    u, d = mode(0, 0), mode(0, 1)
    h = [(1, ()), (-1, ((u, 1), (u, 0))), (-1, ((d, 1), (d, 0))), (1, ((u, 1), (u, 0), (d, 1), (d, 0)))]
    return [(a * b, x + y) for a, x in h for b, y in T]


ph = ev(hole([(1, ())]))
print(f'N = {nu + nd}: <h_0> = {ph:.3f}')
pairs = {'NN of hole, across it (d = -d\')': ((1, 0), (-1, 0)), 'NN of hole, at right angle': ((1, 0), (0, 1)),
         'bond next to hole (1,0)-(2,0)': ((1, 0), (2, 0)), 'bond next to hole (1,0)-(1,1)': ((1, 0), (1, 1)),
         'far bond (2,0)-(2,1)': ((2, 0), (2, 1))}
for nm, (d1, d2) in pairs.items():
    a, b = site_of(np.array(d1)), site_of(np.array(d2))
    bulk = ev(SS(a, b)); ch = ev(hole(SS(a, b))) / ph
    print(f'  {nm:34s} |d-d\'| = {tuple(np.array(d1) - np.array(d2))}:  bulk {bulk:+.3f}   around a hole {ch:+.3f}')
