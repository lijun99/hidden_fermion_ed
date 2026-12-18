"""Numerics summary from the ed2d_batch logs: Hilbert-space dimensions, real/complex arithmetic, wall times per cluster.

Reads results/logs/<job list>/*.log (per-job ed2d.py output: '<cluster name> N=.. nsig=..' and 'sector p|m spin s dim=..
iters=.. (..s)') and batch.done (line, exit code, wall time, arguments). Twisted clusters use complex arithmetic (16 bytes per
amplitude), the others real (8 bytes). Output: results/numerics_summary.txt.
  python analyze_numerics.py [job-list folders ...]
"""
import glob
import os
import re
import sys

import numpy as np

DEFAULT = ['jobs_scan', 'jobs_18', 'jobs_18tp', 'jobs_18bc', 'jobs_nbscan', 'jobs_compress_sf', 'jobs_twpole', 'jobs_tw4x4',
           'jobs_tw4x4q', 'jobs_allk', 'jobs_twist_grid_U8']


def geometry(name):
    return ('4x4' if name.startswith('L1_4_0_L2_0_4') else 'sheared 16' if name.startswith('L1_4_1_L2_0_4')
            else '18 sites' if name.startswith('L1_4_2_L2_m1_4') else name.split('_bc')[0].split('_tw')[0])


def main():
    folders = sys.argv[1:] or DEFAULT
    rows = []
    for f in folders:
        d = os.path.join('results/logs', f)
        if not os.path.isdir(d):
            continue
        times = {}
        if os.path.exists(os.path.join(d, 'batch.done')):
            for line in open(os.path.join(d, 'batch.done')):
                p = line.split('\t')
                if len(p) >= 3 and p[0].strip().isdigit() and p[1].strip() == '0':
                    times[int(p[0])] = float(p[2].rstrip('s'))
        for lg in sorted(glob.glob(os.path.join(d, '*.log'))):
            txt = open(lg).read()
            m = re.match(r'(\S+) N=(\d+)', txt)
            if not m:
                continue
            dims = [int(x) for x in re.findall(r'dim=(\d+)', txt)]
            job = int(os.path.basename(lg).split('_')[0])
            rows.append(dict(folder=f, geo=geometry(m.group(1)), N=int(m.group(2)), cplx='_tw' in m.group(1),
                             dim=max(dims) if dims else 0, time=times.get(job)))
    lines = [__doc__.strip().splitlines()[0], '']
    lines.append(f'{"cluster":12s} {"arith":7s} {"jobs":>4s} {"max dim":>12s} {"vector (GB)":>11s} {"wall time median/max (h)":>26s}')
    for geo in ('4x4', 'sheared 16', '18 sites'):
        for cplx in (False, True):
            sel = [r for r in rows if r['geo'] == geo and r['cplx'] == cplx]
            if not sel:
                continue
            dmax = max(r['dim'] for r in sel)
            t = np.array([r['time'] for r in sel if r['time']]) / 3600
            lines.append(f'{geo:12s} {"complex" if cplx else "real":7s} {len(sel):4d} {dmax:12.3e} {dmax * (16 if cplx else 8) / 1e9:11.2f} '
                         f'{(np.median(t) if len(t) else float("nan")):12.2f} / {(t.max() if len(t) else float("nan")):5.2f}')
    lines.append('')
    lines.append('per job list: ' + ', '.join(f'{f} ({sum(r["folder"] == f for r in rows)})' for f in folders
                                              if any(r['folder'] == f for r in rows)))
    txt = '\n'.join(lines)
    print(txt)
    with open('results/numerics_summary.txt', 'w') as fh:
        fh.write(txt + '\n')


if __name__ == '__main__':
    main()
