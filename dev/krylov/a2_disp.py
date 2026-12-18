import os, sys, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from kr_util import RES, OUT  # noqa: E402
from analyze_cf import lanczos_measure
from analyze_compress_nb import merge_spin0, poles
BONDS = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)]
def fit(K, y, bonds):
    X = np.column_stack([np.ones(len(K))] + [np.cos(K @ np.array(d, float)) for d in bonds])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return c, np.sqrt(np.mean((X @ c - y) ** 2)), np.std(y)
for fn in sys.argv[1:]:
    r = merge_spin0(fn)
    if r is None: continue
    iks = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
    rows = []
    for ik in iks:
        P, W = poles(r, ik, 'c')
        a, b = lanczos_measure(P, W)
        rows.append((*r['ks'][ik], float(r['eps'][ik]), a[0], a[1], a[2], b[0]**2, b[1]**2, b[2]**2))
    A = np.array(rows)
    x = 1 - float(r['n']); mu = float(r['mu'])
    print(f'== {fn.split("/")[-1]}  x={x:.3f} mu={mu:.3f}  nk={len(A)}')
    print('   kx/pi  ky/pi   eps_k    a0-mu   a1-mu   a2-mu   b0^2   b1^2   b2^2   (poles are already measured from mu)')
    for row in sorted(A.tolist(), key=lambda q: q[2]):
        print(f'  {row[0]/np.pi:6.3f} {row[1]/np.pi:6.3f} {row[2]:7.3f} {row[3]:7.3f} {row[4]:7.3f} {row[5]:7.3f} {row[6]:6.3f} {row[7]:6.3f} {row[8]:6.3f}')
    K = A[:, :2]
    for lab, col in (('a1', 4), ('a2', 5), ('b1^2', 7)):
        y = A[:, col]
        c4, rms4, sd = fit(K, y, BONDS[:4])
        c6, rms6, _ = fit(K, y, BONDS)
        sl = np.polyfit(A[:, 2], y, 1)
        cc = np.corrcoef(A[:, 2], y)[0, 1]
        print(f'   {lab:5s} mean {y.mean():6.3f} sd {sd:5.3f} | NN+NNN fit: ' + ' '.join(f'{v:6.3f}' for v in c4) + f' rms {rms4:.3f} | +3rd rms {rms6:.3f} | vs eps_k slope {sl[0]:6.3f} corr {cc:5.2f}')
