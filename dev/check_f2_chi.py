"""Where the (pi,pi) spin composite q_chi = {z_Q, f_Q} sits along the electron's Lanczos chain (CPU, existing data).

Reads the pole_fields --kw --krylov runs (results/pole_fields_kw/*.npz): Gram matrix S over the fields c, d, the two-site
composites nu, nd, sf, pr (all offsets), K of the composites (kw) and the chain vectors l_3..l_6 (kr:n), and B = overlaps
with the pole operators Psi_j and, in the last column, the exact third Lanczos vector l_2 = f_2.

Prints, per run and momentum:
  f2 in ...   content of f_2 in span{e,d} + subset: q_chi (z_Q, f_Q over all offsets), q_chi restricted to nearest
              neighbors (NN) or to NN + next-nearest neighbors (NNN), all spin, all charge, all pair composites
  q_chi along chain: q_chi orthogonalized to span{e,d} (a 2-dim space); average fraction of it on l_2, and on l_2..l_6
  Psi:        dominant pole: q~ content R/V^2, content in K_3 = span{c, q~, f_2} and K_7 (+ l_3..l_6), and in span{e,d}+q_chi

  python dev/check_f2_chi.py results/pole_fields_kw/*.npz [--out results/f2_chi.txt]
"""
import argparse
import os

import numpy as np


def content(S, B, C, cut=1e-10):
    Ss = C.conj().T @ S @ C
    Bs = C.conj().T @ B
    w, V = np.linalg.eigh((Ss + Ss.conj().T) / 2)
    keep = w > cut * w.max()
    Z = V[:, keep].conj().T @ Bs
    return (np.abs(Z) ** 2 / w[keep, None]).sum(axis=0).real


def orthonormal(S, X, cut=1e-10):
    """Columns of X (field coordinates) -> orthonormal basis of their span in the metric S."""
    G = X.conj().T @ S @ X
    w, V = np.linalg.eigh((G + G.conj().T) / 2)
    keep = w > cut * w.max()
    return X @ V[:, keep] / np.sqrt(w[keep])


def analyze(fn, L=4):
    r = dict(np.load(fn))
    labs = [s.split(':') for s in r['labs']]
    n = len(labs)
    idx = {(t, int(a), int(b)): i for i, (t, a, b) in enumerate(labs)}
    ds = sorted({(int(a), int(b)) for t, a, b in labs if t in ('nu', 'nd', 'sf', 'pr')})

    def unit(key):
        u = np.zeros(n, dtype=complex)
        u[idx[key]] = 1
        return u

    def dist(d):
        dx, dy = (min(d[0], L - d[0]), min(d[1], L - d[1]))
        return dx + dy, max(dx, dy)

    NN = [d for d in ds if dist(d) == (1, 1)]
    NNN = [d for d in ds if dist(d) == (2, 1)]
    wQ = {d: (-1.0) ** (d[0] + d[1]) for d in ds}

    def chi(dset):
        z = sum(wQ[d] * (unit(('nu',) + d) - unit(('nd',) + d)) / 2 for d in dset)
        f = sum(wQ[d] * unit(('sf',) + d) for d in dset)
        return [z, f]

    ed = [unit(('c', 0, 0)), unit(('d', 0, 0))]
    two = [i for i, (t, _, _) in enumerate(labs) if t in ('c', 'd', 'nu', 'nd', 'sf', 'pr')]
    cols = lambda vs: np.array(vs).T  # noqa: E731
    sub = {'chiQ': cols(ed + chi(ds)), 'chiNN': cols(ed + chi(NN)), 'chiNN2': cols(ed + chi(NN + NNN)),
           'spin': cols(ed + [unit(('nu',) + d) - unit(('nd',) + d) for d in ds] + [unit(('sf',) + d) for d in ds]),
           'charge': cols(ed + [unit(('nu',) + d) + unit(('nd',) + d) for d in ds]),
           'pair': cols(ed + [unit(('pr',) + d) for d in ds])}
    kr = sorted((int(a), i) for i, (t, a, b) in enumerate(labs) if t == 'kr')
    x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
    out = []
    for ik in r['kidx']:
        S, B = r[f'S_{ik}'], r[f'B_{ik}']
        npol = len(r[f'pole_s_{ik}'])
        b2 = B[:, npol]                                         # (u_a | l_2)
        k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
        c_all = content(S, b2[:, None], np.eye(n)[:, two])[0]
        cf = {name: content(S, b2[:, None], C)[0] for name, C in sub.items()}
        # l_2 in field coordinates (it lies in the two-site span): y = S_tt^+ b_t
        St = S[np.ix_(two, two)]
        w, V = np.linalg.eigh((St + St.conj().T) / 2)
        keep = w > 1e-10 * w.max()
        y = np.zeros(n, dtype=complex)
        y[two] = V[:, keep] @ ((V[:, keep].conj().T @ b2[two]) / w[keep])
        # q_chi orthogonalized to span{e,d}
        E = cols(ed)
        Xc = cols(chi(ds))
        Xc = Xc - E @ np.linalg.solve(E.conj().T @ S @ E, E.conj().T @ S @ Xc)
        Qc = orthonormal(S, Xc)
        on2 = np.abs(Qc.conj().T @ b2) ** 2                     # |(chi_i | l_2)|^2
        onn = [np.abs(Qc.conj().T @ S[:, i]) ** 2 for _, i in kr]  # |(chi_i | l_n)|^2, n = 3..6
        frac2 = on2.sum() / Qc.shape[1]
        frac26 = (on2.sum() + sum(o.sum() for o in onn)) / Qc.shape[1]
        # dominant pole
        shares = r[f'pole_share_{ik}']
        if npol == 0:
            out.append(dict(x=x, tp=float(r['tp']), k=k, call=c_all, cf=cf, frac2=frac2, frac26=frac26, s=np.nan,
                            share=np.nan, qt=np.nan, K3=np.nan, K7=np.nan, chiP=np.nan))
            continue
        j = int(np.argmax(shares))
        qt = r[f'pole_R_{ik}'][j] / r[f'pole_V2_{ik}'][j]
        ov2 = abs(np.vdot(y, B[:, j])) ** 2                     # |(l_2 | Psi)|^2
        ovn = [abs(B[i, j]) ** 2 for _, i in kr]
        chiP = content(S, B[:, [j]], sub['chiQ'])[0]
        out.append(dict(x=x, tp=float(r['tp']), k=k, call=c_all, cf=cf, frac2=frac2, frac26=frac26, s=r[f'pole_s_{ik}'][j],
                        share=shares[j], qt=qt, K3=qt + ov2, K7=qt + ov2 + sum(ovn), chiP=chiP))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--out')
    a = ap.parse_args()
    hdr = (f'{"run":40s} {"x":>5s} {"tp":>5s} {"k/pi":>13s} | f2 in: {"all":>5s} {"chiQ":>5s} {"chNN":>5s} {"chN2":>5s} '
           f'{"spin":>5s} {"chrg":>5s} {"pair":>5s} | chi on l2 {"l2-6":>5s} | Psi: {"s":>6s} {"shr":>4s} {"q~":>5s} '
           f'{"K3":>5s} {"K7":>5s} {"chiQ":>5s}')
    lines = [__doc__.strip().splitlines()[0], 'f2 in: content of f_2 in span{e,d}+subset (chNN: q_chi on nearest-neighbor '
             'offsets only; chN2: NN+NNN). chi on l2 / l2-6: average fraction of the q_chi plane (orthogonal to e,d) on l_2 and '
             'on l_2..l_6. Psi: dominant pole, content in span{c,q~}, K_3, K_7 and span{e,d}+q_chi.', '', hdr]
    for fn in sorted(a.files):
        tag = os.path.basename(fn).replace('L1_4_0_L2_0_4_', '').replace('.npz', '')[:40]
        for d in analyze(fn):
            cf = d['cf']
            lines.append(f'{tag:40s} {d["x"]:5.3f} {d["tp"]:5.2f} ({d["k"][0]:+.2f},{d["k"][1]:+.2f}) | {d["call"]:12.4f} '
                         f'{cf["chiQ"]:5.3f} {cf["chiNN"]:5.3f} {cf["chiNN2"]:5.3f} {cf["spin"]:5.3f} {cf["charge"]:5.3f} '
                         f'{cf["pair"]:5.3f} | {d["frac2"]:9.3f} {d["frac26"]:5.3f} | {d["s"]:+11.3f} {d["share"]:4.2f} '
                         f'{d["qt"]:5.3f} {d["K3"]:5.3f} {d["K7"]:5.3f} {d["chiP"]:5.3f}')
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
