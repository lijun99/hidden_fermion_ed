"""Compact table of phi content per run and k (from analyze_phi bases): position, g^2, content in z_Q f_Q, the (1/2,1/2) star,
the split electron (q = 0 star), {Q, (1/2,1/2)} after q_s, all spin two-site, W, W + KW. Sigma_c poles listed for reference.
  python dev/phi_summary.py results/phi_fields/*.npz"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_phi as A  # noqa: E402

print(f'{"run":44s} {"k/pi":>13s} {"kind":4s} {"s":>6s} {"R":>6s} | {"Q":>5s} {"hh":>5s} {"qs":>5s} {"qs+Q":>5s} {"+hh":>5s} '
      f'{"spin":>5s} {"W":>5s} {"W+KW":>5s}')
for fn in sorted(sys.argv[1:]):
    r = dict(np.load(fn))
    bs = A.bases(r['labs'])
    st = {n: bs['s1:' + n][:, 2:] for n in A.NAMES}
    ed = bs['ed']
    extra = {'qsQ': np.hstack([ed, st['0'], st['Q']]), 'qsQh': np.hstack([ed, st['0'], st['Q'], st['(.5,.5)']])}
    for ik in r['kidx']:
        if f'S_{ik}' not in r:                                     # k not finished yet
            continue
        S, B = r[f'S_{ik}'], r[f'B_{ik}']
        c = {k: A.content(S, B, C) for k, C in list(bs.items()) + list(extra.items())}
        k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
        for j, kind in enumerate(r[f'pole_kind_{ik}']):
            q = c['ed'][j]
            print(f'{os.path.basename(fn)[14:58]:44s} ({k[0]:+.2f},{k[1]:+.2f}) {kind:4s} {r[f"pole_s_{ik}"][j]:+6.3f} '
                  f'{r[f"pole_R_{ik}"][j]:6.3f} | {c["s1:Q"][j] - q:5.2f} {c["s1:(.5,.5)"][j] - q:5.2f} {c["s1:0"][j] - q:5.2f} '
                  f'{c["qsQ"][j]:5.2f} {c["qsQh"][j]:5.2f} {c["spin"][j]:5.2f} {c["W"][j]:5.2f} {c.get("W+KW", c["W"])[j]:5.2f}')
