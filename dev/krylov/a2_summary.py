import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from kr_util import RES, OUT  # noqa: E402
from analyze_cf import lanczos_measure
from analyze_compress_nb import merge_spin0, poles
print('run                                    U  x     | a1: mean slope corr | a2: mean slope corr rms_res sd | b1^2: mean min max  slope(eps^2) corr')
for fn in sys.argv[1:]:
    r = merge_spin0(fn)
    if r is None: continue
    iks = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
    A = []
    for ik in iks:
        P, W = poles(r, ik, 'c')
        a, b = lanczos_measure(P, W)
        A.append((float(r['eps'][ik]), a[1], a[2], b[1]**2))
    A = np.array(A); e = A[:, 0]
    out = []
    for col in (1, 2):
        y = A[:, col]; s, c0 = np.polyfit(e, y, 1)
        out.append((y.mean(), s, np.corrcoef(e, y)[0, 1], np.sqrt(np.mean((y - s*e - c0)**2)), y.std()))
    y = A[:, 3]; e2 = e**2 - (e**2).mean(); s2 = np.polyfit(e2, y, 1)[0]
    tag = fn.split('/')[-1].replace('_tAA1_tAB1_tBB1', '').replace('.npz', '')
    x = 1 - float(r['n'])
    print(f'{tag:38s} {float(r["U"]):3.0f} {x:5.3f} | {out[0][0]:5.2f} {out[0][1]:5.2f} {out[0][2]:5.2f} | {out[1][0]:5.2f} {out[1][1]:5.2f} {out[1][2]:5.2f} {out[1][3]:5.2f} {out[1][4]:5.2f} | {y.mean():5.1f} {y.min():5.1f} {y.max():5.1f} {s2:6.2f} {np.corrcoef(e2,y)[0,1]:5.2f}')
