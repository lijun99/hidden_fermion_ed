"""Kondo-mapping test, part A2: restrict to poles above mu with the phi pole above them and the q~ level above both (the
level-repulsion geometry of the antinodal pseudogap pole); antinodal subset; U tracking."""
import glob, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hubbard_levels as h  # noqa: E402

files = []
for d in ('ed2d_scan', 'ed2d18', 'ed2d_tw4x4', 'ed2d_twpole'):
    files += sorted(glob.glob(os.path.join(h.REPO, 'results', d, '*.npz')))
with Pool(8) as p:
    rows = [d for part in p.map(h.analyze, files) for d in part]
import json
json.dump([{k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in d.items()} for d in rows], open(os.path.join(h.OUT, 'rows_all.json'), 'w'))
A = [d for d in rows if d['s1'] > 0 and d['ephi'] > d['s1'] and d['Delta'] > 0]
def antin(d):
    k = np.abs(d['k'])
    return min(np.hypot(k[0] - 1, k[1]), np.hypot(k[0], k[1] - 1)) <= 0.2
AN = [d for d in A if antin(d) and d['tp'] < 0]
g = lambda key, S: np.array([d[key] for d in S])
L = [__doc__, f'all strong poles {len(rows)}; class A (0 < s1 < eps_phi, Delta > 0) {len(A)}; of which antinodal (within 0.2 pi, t\' = -0.3) {len(AN)}', '']
for lab, S in (('class A', A), ('antinodal', AN)):
    s1, w, ep, sLR, wLR = g('s1', S), g('w', S), g('ephi', S), g('sLR', S), g('wLR', S)
    L.append(f'{lab} ({len(S)} poles; U = {sorted(set(g("U", S)))}, x = {sorted(set(np.round(g("x", S), 3)))})')
    L.append(f'  three-level: median |s_LR - s1| {np.median(np.abs(sLR - s1)):.3f}t (90 pct {np.percentile(np.abs(sLR - s1), 90):.3f}t), '
             f'median s_LR/s1 {np.median(sLR / s1):.2f}; median w_LR/w {np.median(wLR / w):.2f} (10-90 pct {np.percentile(wLR / w, 10):.2f}-{np.percentile(wLR / w, 90):.2f})')
    L.append(f'  composition beyond q~: phi share median {np.median(g("compphi", S)):.2f} (10-90 pct {np.percentile(g("compphi", S), 10):.2f}-'
             f'{np.percentile(g("compphi", S), 90):.2f}); N_comp median {np.median(g("ncomp", S)):.2f}')
    L.append(f'  levels: eps_phi median {np.median(ep):.2f}t, g2 median {np.median(g("g2", S)):.2f}t^2, Delta median {np.median(g("Delta", S)):.2f}t, '
             f'eps_phi/s1 median {np.median(ep / s1):.1f}; w median {np.median(w):.3f}')
    sl = np.polyfit(ep, s1, 1)[0]
    L.append(f'  pinning: d s1/d eps_phi = {sl:.2f} (corr {np.corrcoef(ep, s1)[0, 1]:.2f}); corr(s1, w) = {np.corrcoef(s1, w)[0, 1]:.2f}, '
             f'corr(log s1, log w) = {np.corrcoef(np.log(s1), np.log(w))[0, 1]:.2f}')
    L.append('')
# U tracking for class A: same cluster/bc/x/k present at U = 8, 12, 16
grp = {}
for d in A:
    grp.setdefault((d['geo'], d['bc'], round(d['x'], 4), tuple(np.round(d['k'], 2))), {})[d['U']] = d
L.append('class A tracked over U = 8, 12, 16 (s1, w, eps_phi, g2, Delta):')
for kk, gd in sorted(grp.items()):
    if len(gd) == 3:
        L.append(f'  {kk[0]} {kk[1]} x={kk[2]} k={kk[3]}: ' + ';  '.join(
            f'U{U:g} s1 {gd[U]["s1"]:.3f} w {gd[U]["w"]:.3f} e_phi {gd[U]["ephi"]:.2f} g2 {gd[U]["g2"]:.2f} D {gd[U]["Delta"]:.1f}' for U in sorted(gd)))
out = '\n'.join(L); print(out); open(os.path.join(h.OUT, 'classA.txt'), 'w').write(out + '\n')
