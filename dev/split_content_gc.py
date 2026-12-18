"""Split-electron and q~ content of the Sigma_c poles from the electron spectrum alone (any ed2d.py run, incl. 18 sites).

For a pole s_j of Sigma_c (a zero of G_c) with operator Psi_j = (s_j - L)^{-1} c_k:
  q~ content   R_j / V^2,  V^2 = sum_j R_j (the second link b_1^2)
  q_s content  w_s = G_R(s_j)^2 (1/n_R + 1/n_A) / (-G'(s_j)),  G = G_R + G_A split into removal and addition parts
(q_s = n_A c_R - n_R c_A, the electron split into its removal and addition parts; see dev/pole_fields_split.py, where the
projection reproduces w_s to all digits). Both are invariant under the normalization of G. The pole share is the
slope share f1 of python/analyze_sigpole.py: c_j = R_j/(s_j^2 + w0^2), share = c_j / sum c.
With the e and d spectra (kinds e, d, c; cross terms by polarization, G_ed = (G_c - G_e - G_d)/2, as in
python/analyze_compress_nb.py) two more columns follow, since span{e,d,q_s} = span{e,d,c_R}:
  ed+qs   content of span{e,d,q_s}: Gram (e|e), (e|d), (e|c_R) = removal weight of G_ec, (c_R|c_R) = n_R; overlaps
          (e|Psi) = G_ec(s), (c_R|Psi) = G_R(s); norm (Psi|Psi) = -G_c'(s)
  qs_os   fraction of q_s = c_R - n_R c (n_R normalized) itself in span{e,d}
  dq      |ed+qs via q - ed+qs via c|: the same content with the cross terms from q = d - e, G_ed = (G_e + G_d - G_q)/2
          (needs the q spectrum; separate Lanczos runs per field, so this measures their resolution at s)
Prints, per run and k, the poles with share >= --fmin (default 0.3).

  python dev/split_content_gc.py results/ed2d18/*.npz [--fmin 0.3] [--w0 0.3] [--out FILE]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
from analyze_compress_nb import merge_spin0, poles  # noqa: E402
from analyze_sigpole import sigma_poles, tag_of  # noqa: E402


def split_content(P, W, s):
    """w_s at each s (P: energies relative to mu, W: weights)."""
    W = W / W.sum()
    R, A = P < 0, P >= 0
    nR, nA = W[R].sum(), W[A].sum()
    GR = (W[R][None, :] / (s[:, None] - P[R][None, :])).sum(1)
    dG = -(W[None, :] / (s[:, None] - P[None, :]) ** 2).sum(1)
    return GR ** 2 * (1 / nR + 1 / nA) / (-dG), GR, nR


def side(r, ik, kind):
    """(P, W, removal mask) of one kind."""
    P, W = poles(r, ik, kind)
    return P, W, P < 0


def ed_split(r, ik, s, route='c'):
    """(content of span{e,d,q_s} at each s, fraction of q_s in span{e,d}); unnormalized weights, all kinds alike.
    route: the cross terms (e|d), G_ed by polarization via c = e + d ('c') or via q = d - e ('q', needs the q spectrum)."""
    sp = {k: side(r, ik, k) for k in (('c', 'e', 'd', 'q') if route == 'q' else ('c', 'e', 'd'))}
    g = lambda k, z, m=None: (sp[k][1][m if m is not None else slice(None)] / (z - sp[k][0][m if m is not None else slice(None)])).sum()
    w = lambda k, m=None: sp[k][1][m if m is not None else slice(None)].sum()
    mR = {k: sp[k][2] for k in sp}
    nc = w('c')
    nR = w('c', mR['c'])
    # Gram of (e, d, c_R); cross weights by polarization (c = e + d, or q = d - e)
    pol = ((lambda c, e, d, q: (c - e - d) / 2) if route == 'c' else (lambda c, e, d, q: (e + d - q) / 2))
    ee, dd = w('e'), w('d')
    ed = pol(nc, ee, dd, w('q') if route == 'q' else None)
    edR = pol(w('c', mR['c']), w('e', mR['e']), w('d', mR['d']), w('q', mR['q']) if route == 'q' else None)
    eR = w('e', mR['e']) + edR                                 # (e|c_R) = <e+ c> removal = W_e^R + W_ed^R
    dR = w('d', mR['d']) + edR
    S = np.array([[ee, ed, eR], [ed, dd, dR], [eR, dR, nR]])
    out = []
    for z in s:
        Ge, Gd, Gc = g('e', z), g('d', z), g('c', z)
        Ged = pol(Gc, Ge, Gd, g('q', z) if route == 'q' else None)
        GR = g('c', z, mR['c'])
        B = np.array([Ge + Ged, Gd + Ged, GR])                 # (e|Psi) = G_ec = G_e + G_ed, (d|Psi) = G_d + G_ed
        norm = (sp['c'][1] / (z - sp['c'][0]) ** 2).sum()      # -G'(s)
        out.append(B @ np.linalg.solve(S, B) / norm)
    v = np.array([-nR / nc, -nR / nc, 1.0])                    # q_s = c_R - (n_R/n_c) (e + d)
    qq = v @ S @ v
    b = S[:2] @ v
    os_ = b @ np.linalg.solve(S[:2, :2], b) / qq
    return np.array(out), os_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--fmin', type=float, default=0.3)
    ap.add_argument('--w0', type=float, default=0.3)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    lines = [__doc__.strip().splitlines()[0], f'w0 = {a.w0:g}, poles with share >= {a.fmin:g}', '',
             f'{"run":31s} {"x":>6s} {"gap":>6s} {"k/pi":>13s} {"n_k":>5s} {"s":>6s} {"share":>5s} {"R/V2":>5s} {"w_s":>5s} {"ed+qs":>5s} {"qs_os":>5s}'
             f' {"dq":>7s}']
    dmax = []
    for fn in sorted(a.files):
        r = merge_spin0(fn)
        if r is None:
            continue
        tag, x = tag_of(fn, r)
        gap = float(r.get('ritz_gap', np.nan))
        for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
            P, W = poles(r, ik, 'c')
            s, R = sigma_poles(P, W)
            c = R / (s ** 2 + a.w0 ** 2)
            f = c / c.sum()
            sel = np.where(f >= a.fmin)[0]
            if not len(sel):
                continue
            ws, GR, nR = split_content(P, W, s[sel])
            eq, qos = ed_split(r, ik, s[sel]) if all(f'P_m_{ik}_{kd}_{tr}' in r for kd in 'ed' for tr in ('cos', 'exp')
                                                      if f'P_m_{ik}_c_{tr}' in r) else (np.full(len(sel), np.nan), np.nan)
            dq = np.full(len(sel), np.nan)                     # two-route check: ed+qs with G_ed via q instead of via c
            if not np.isnan(eq).all() and any(f'P_m_{ik}_q_{tr}' in r for tr in ('cos', 'sin', 'exp')):
                dq = np.abs(ed_split(r, ik, s[sel], route='q')[0] - eq)
                dmax.append((float(np.nanmax(dq)), tag, ik))
            k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            for j, w, e2, d2 in zip(sel, ws, eq, dq):
                rv = R[j] / R.sum()
                lines.append(f'{tag:31s} {x:6.3f} {gap:6.3f} ({k[0]:+.2f},{k[1]:+.2f}) {nR:5.2f} {s[j]:+6.2f} {f[j]:5.2f} '
                             f'{rv:5.2f} {w:5.2f} {e2:5.2f} {qos:5.2f} {d2:7.1e}')
    if dmax:
        m = max(dmax)
        lines += ['', f'Two-route check of ed+qs (|via q - via c|, G_ed by polarization): {len(dmax)} k-points, max {m[0]:.1e} '
                      f'({m[1]}, k index {m[2]}), median {np.median([d[0] for d in dmax]):.1e}']
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
