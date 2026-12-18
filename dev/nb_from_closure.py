"""4x4 clusters only (NN offsets taken mod 4). Usage: python dev/nb_from_closure.py results/closure_fields/*n5*.npz
Table III '+neighbors' from existing closure_fields runs: near lam_n/lam_c for {c,d} and {c,d,x_o,x_s,s_f}
(x_o ~ sum_NN nd, x_s ~ sum_NN nu, s_f ~ sum_NN sf; span-only, so constants drop)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from closure_fields import closure, lam_c


for fn in sys.argv[1:]:
    r = dict(np.load(fn))
    labs = [s.split(':') for s in r['labs']]
    n = len(labs)
    mu = float(r['mu']); w0s = [float(w) for w in r['w0s']]; iw = w0s.index(0.3)
    # NN offsets: |d| = 1 as lattice vectors modulo the cluster; use the stored offset representative and its distance
    def isnn(a, b):
        a, b = int(a), int(b)
        for sa in (a, a - 4, a + 4):
            for sb in (b, b - 4, b + 4):
                if abs(sa) + abs(sb) == 1:
                    return True
        return False
    X = np.zeros((n, 5), dtype=complex)
    X[0, 0] = 1; X[1, 1] = 1
    cnt = {}
    for i, (t, *ab) in enumerate(labs):
        if t in ('nd', 'nu', 'sf') and len(ab) == 2 and isnn(*ab):
            X[i, {'nd': 2, 'nu': 3, 'sf': 4}[t]] = 0.25
            cnt[t] = cnt.get(t, 0) + 1
    assert labs[0][0] == 'c' and labs[1][0] == 'd', labs[:2]
    print(fn.split('/')[-1], 'NN counts', cnt, 'L1', r.get('L1'), 'L2', r.get('L2'))
    for ik in r['kidx']:
        if f'G_{ik}' not in r:
            continue
        S, M1, G = r[f'S_{ik}'], r[f'M1_{ik}'], r[f'G_{ik}'][iw]
        Sx, Mx, Gx = X.conj().T @ S @ X, X.conj().T @ M1 @ X, X.conj().T @ G @ X
        lc = lam_c(r, ik, 0.3)[0]
        ed = closure(Sx, Mx, Gx, 1j * 0.3 + mu, mu, 0.3, [0, 1], 1e-8)
        nb = closure(Sx, Mx, Gx, 1j * 0.3 + mu, mu, 0.3, [0, 1, 2, 3, 4], 1e-8)
        k = r['ks'][ik] / np.pi
        print(f'  ik={ik:2d} k/pi=({k[0]:+.2f},{k[1]:+.2f}) lam_c={lc:6.3f}  ed near {ed["near"]/lc:6.3f} prop {ed["prop"]/lc:6.3f} | nb near {nb["near"]/lc:6.3f} prop {nb["prop"]/lc:6.3f} rank {nb["rank"]}')
