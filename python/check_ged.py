"""Two-route check of the off-diagonal on-site Green's function G_ed, per run.

G_ed is never computed directly: it follows from diagonal spectra by polarization (paper Eq. Ged_pol), and every spectrum
comes from its own Lanczos run. Since c = e + d and q = d - e, the two routes
    via c: G_ed = (G_c - G_ee - G_dd)/2,      via q: G_ed = (G_ee + G_dd - G_q)/2
agree exactly in the model (equivalently G_c + G_q = 2(G_ee + G_dd)); their difference measures the Ritz resolution of the
four separate runs. Errors are relative to max(|G_ee| + |G_dd|) on the same grid:
  m0, m1, m2   moments sum W P^n (exact up to rounding: tests the data, not the resolution)
  iw0          G at z = i w0 on the imaginary axis (w0 = 0.02t, the compression/closure slope point; 0.1t)
  A(mu)        broadened spectral function, |w| <= wwin around mu, Lorentzian eta (default 0.1t, 2t)
  A(all)       the same over the full spectrum, eta 0.1t and 0.3t
Max over k per run; runs without a q spectrum are listed as skipped.
  python python/check_ged.py results/ed2d_pQ/*.npz [--eta 0.1] [--wwin 2] [--tol 0.02] [--out results/check_ged.txt]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_compress_nb import ged_err, merge_spin0  # noqa: E402


def lorentz(w, eta):
    return lambda P, W: (W[:, None] * eta / np.pi / ((w[None, :] - P[:, None]) ** 2 + eta ** 2)).sum(0)


def run_errors(r, eta, wwin):
    """Max over k of each error measure; None if no k has the four spectra."""
    ks = sorted(set(r['ks_m'].tolist()) | set(r['ks_p'].tolist()))
    wm = np.linspace(-wwin, wwin, 801)
    wa = np.linspace(-100, 100, 10001)                       # covers every Ritz pole (|w| < 80t on our clusters)
    tests = {'m0': lambda P, W: W.sum(), 'm1': lambda P, W: (W * P).sum(), 'm2': lambda P, W: (W * P ** 2).sum(),
             'iw0=0.02': lambda P, W: (W / (0.02j - P)).sum(), 'iw0=0.1': lambda P, W: (W / (0.1j - P)).sum(),
             f'A(mu) eta={eta:g}': lorentz(wm, eta), 'A(all) eta=0.1': lorentz(wa, 0.1), 'A(all) eta=0.3': lorentz(wa, 0.3)}
    out, nk = {k: 0.0 for k in tests}, 0
    for ik in ks:
        e = {name: ged_err(r, ik, fn) for name, fn in tests.items()}
        if e['m0'] is None:
            continue
        nk += 1
        for name, v in e.items():
            out[name] = max(out[name], v)
    return (out, nk) if nk else (None, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--eta', type=float, default=0.1)
    p.add_argument('--wwin', type=float, default=2.0)
    p.add_argument('--tol', type=float, default=0.02, help='flag runs whose G_ed(i 0.02) or A(mu) discrepancy exceeds this')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    lines = [__doc__.strip().splitlines()[0], '']
    head, skipped, flagged = None, [], []
    for fn in sorted(a.files):
        r = merge_spin0(fn)
        if r is None:
            continue
        tag = os.path.basename(fn).replace('_tAA1_tAB1_tBB1', '').replace('.npz', '')
        e, nk = run_errors(r, a.eta, a.wwin)
        if e is None:
            skipped.append(tag)
            continue
        if head is None:
            head = f'{"run":>52s} {"nk":>3s} ' + ' '.join(f'{k:>15s}' for k in e)
            lines.append(head)
        lines.append(f'{tag[:52]:>52s} {nk:3d} ' + ' '.join(f'{v:15.1e}' for v in e.values()))
        key = [k for k in e if k.startswith('A(mu)')][0]
        if max(e['iw0=0.02'], e[key]) > a.tol:
            flagged.append(f'{tag} (iw0 {e["iw0=0.02"]:.3f}, A(mu) {e[key]:.3f})')
    lines += ['', f'flagged (iw0=0.02 or A(mu) above {a.tol:g}): {len(flagged)}' + (': ' + '; '.join(flagged) if flagged else ''),
              f'skipped (no c, q, e and d spectra at any k): {len(skipped)}' + (': ' + '; '.join(skipped) if skipped else '')]
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
