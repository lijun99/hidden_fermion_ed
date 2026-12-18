"""Operator content of the poles of the electron self-energy: how much of each pole is q~, chi = {z_Q, f_Q}, r_Q, or else.

Exact structure (Hubbard): Sigma_c(z) = V^2 [(z - Q L Q)^{-1}]_{q~ q~}, with Q projecting out the electron. Each pole s_j of Sigma_c is
an eigenstate Psi_j of Q L Q (metric (A|B) = <{A, B^+}>), with residue R_j = V^2 |(q~|Psi_j)|^2.

For a field basis B containing e, d, build the orthonormal frame (c, q~, chi_1, chi_2, [r]) by Gram-Schmidt in the S = M0 metric
(c = e + d first, then q = d - e, then the other fields in the given order). With G_B(z) the exact Green's matrix of B in that
frame, the resolvent of Q L Q restricted to B_perp = B minus c is
    R_perp(z) = [ (G_B(z)^{-1})_{perp, perp} ]^{-1}          (Schur complement; c in B, so the memory of B is that of B_perp)
and its residue at s_j is (P_B Psi_j)(P_B Psi_j)^+ summed over states at s_j. Using only the q~ column filters out states that
the electron cannot reach:  r_b = Res[b, q~] / sqrt(Res[q~, q~]),  so
    content_q  = |r_q~|^2  (= R_j / V^2 exactly: check),
    content_chi = sum over chi frame vectors |r_b|^2,  content_r = |r_r|^2,  else = 1 - sum.
Residue estimate: Res ~ i eta R_perp(s_j + i eta), checked at two values of eta.

Pole selection per k: poles of Sigma_c ranked by their low-energy slope contribution c_j = R_j / (s_j^2 + w0^2), w0 = 0.3;
listed if c_j >= share * lam_c (default 0.15) or the top one. Also the half-filled Mott pole (top pole) at every k.

  python dev/pole_content.py results/ed2d_pQ/*.npz [--fields SzQ,SfQ,RQ] [--share 0.15] [--out FILE]
      [--merge results/ed2d_nearQ/A results/ed2d_nearQ/C ...]   (same-name runs with more fields, e.g. SzA,SfA)
Groups: SzQ, SfQ -> chi; R<tag> -> r; Sz<tag>, Sf<tag> -> <tag>. Absorption: cumulative bases ed, +chi, +each further group.
"""
import argparse
import os
import sys

import numpy as np

_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
from analyze_compress_nb import GkN, merge_spin0, poles  # noqa: E402
from analyze_sigpole import sigma_poles, tag_of  # noqa: E402


def frame(S, basis, groups, cut=1e-8):
    """Columns of T: S-orthonormal frame vectors (coefficients in the field basis); labels per column."""
    n = len(basis)
    ie, idd = basis.index('e'), basis.index('d')
    seeds, labels = [], []
    u = np.zeros(n); u[ie] = u[idd] = 1; seeds.append(u); labels.append('c')
    u = np.zeros(n); u[idd] = 1; u[ie] = -1; seeds.append(u); labels.append('q')
    for i, a in enumerate(basis):
        if a in ('e', 'd'):
            continue
        u = np.zeros(n); u[i] = 1; seeds.append(u); labels.append(groups[a])
    T, lab = [], []
    scale = np.trace(S) / n
    for u, l in zip(seeds, labels):
        v = u.copy()
        for t in T:
            v = v - (t @ S @ v) * t
        nrm = v @ S @ v
        if nrm < cut * scale:
            continue
        T.append(v / np.sqrt(nrm)); lab.append(l)
    return np.array(T).T, lab


def content(r, ik, basis, groups, s, etas=(1e-3, 3e-3)):
    g = GkN(r, ik, basis)
    S = g.moment(0)
    T, lab = frame(S, basis, groups)
    out = []
    for eta in etas:
        z = s + 1j * eta
        G = T.T @ g.G(z) @ T
        Gi = np.linalg.inv(G)
        Rp = np.linalg.inv(Gi[1:, 1:])
        Res = 1j * eta * Rp
        rq2 = Res[0, 0].real
        col = Res[:, 0] / np.sqrt(abs(rq2))
        w = np.abs(col) ** 2
        d = dict(q=w[0])
        for name in dict.fromkeys(lab[1:]):
            if name == 'q':
                continue
            d[name] = sum(w[i] for i, l in enumerate(lab[1:]) if l == name)
        d['else'] = 1 - sum(d.values())
        out.append(d)
    return out


def absorption(r, ik, basis, s, P, W, w=0.15):
    """Pole-centered closure (the paper's lam_n/lam_c, evaluated at z = s + i w instead of i w0): residual of the projection
    onto basis, on the band of Omega + Re Sigma_n(z) nearest s, relative to the electron."""
    g = GkN(r, ik, basis)
    S, M1 = g.moment(0), g.moment(1)
    sv, U = np.linalg.eigh(S)
    keep = sv > 1e-6 * sv.max()
    Sih = U[:, keep] / np.sqrt(sv[keep])
    Om = Sih.T @ M1 @ Sih
    z = s + 1j * w
    Sn = z * np.eye(len(Om)) - Om - np.linalg.inv(Sih.T @ g.G(z) @ Sih)
    ev, V = np.linalg.eigh(Om + (Sn.real + Sn.real.T) / 2)
    v = V[:, int(np.argmin(np.abs(ev - s)))]
    lam_n = -(v @ ((Sn.imag + Sn.imag.T) / 2) @ v) / w
    Wn = W / W.sum()
    Sc = z - (Wn * P).sum() - 1 / (Wn / (z - P)).sum()
    return lam_n / (-Sc.imag / w)


def load(fn, merge):
    """merge_spin0(fn), plus the spectra of same-name runs in the merge directories (keys not already present)."""
    import os
    r = merge_spin0(fn)
    if r is None:
        return None
    for d in merge:
        f2 = os.path.join(d, os.path.basename(fn))
        if not os.path.exists(f2):
            continue
        q = merge_spin0(f2)
        assert abs(float(q['E0']) - float(r['E0'])) < 1e-8, (fn, f2, float(q['E0']), float(r['E0']))
        for key, v in q.items():
            if key.startswith(('P_', 'W_')) and key not in r:
                r[key] = v
    return r


def group_of(f):
    if f in ('SzQ', 'SfQ'):
        return 'chi'
    if f.startswith('R'):
        return 'r'
    if f.startswith(('Sz', 'Sf')):
        return f[2:]
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--fields', default='SzQ,SfQ,RQ')
    p.add_argument('--w0', type=float, default=0.3)
    p.add_argument('--share', type=float, default=0.15)
    p.add_argument('--emax', type=float, default=1.5)
    p.add_argument('--out', default=None)
    p.add_argument('--merge', nargs='*', default=[])
    a = p.parse_args()
    extra = a.fields.split(',')
    groups = {f: group_of(f) for f in extra}
    gnames = list(dict.fromkeys(groups.values()))
    basis = ('e', 'd') + tuple(extra)
    bases = [('e', 'd')] + [('e', 'd') + tuple(f for f in extra if gnames.index(groups[f]) <= i) for i in range(len(gnames))]
    lines = [__doc__.strip().splitlines()[0], f'basis {basis}; w0 = {a.w0}; listed poles: top, or share >= {a.share}, |s| < {a.emax}',
             '', f'{"run":31s} {"x":>5s} {"k/pi":>13s} {"eps":>5s} {"lam_c":>6s} | {"s":>6s} {"R":>5s} {"share":>5s} | '
             + ' '.join(f'{g:>5s}' for g in ['q'] + gnames + ['else']) + f' | {"R/V2":>5s} {"d_eta":>6s} | absorb: '
             + ' '.join(f'{g:>5s}' for g in ['ed'] + ['+' + g for g in gnames])]
    for fn in sorted(a.files):
        r = load(fn, a.merge)
        if r is None:
            continue
        if not all(f'P_m_0_{x}_{t}' in r for x in extra for t in ('cos', 'exp') if f'P_m_0_c_{t}' in r):
            continue
        tag, x = tag_of(fn, r)
        for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
            P, W = poles(r, ik, 'c')
            s, R = sigma_poles(P, W)
            V2 = R.sum()
            c = R / (s ** 2 + a.w0 ** 2)
            lam = c.sum()
            order = np.argsort(-c)
            k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            for rank, j in enumerate(order):
                if rank > 0 and (c[j] < a.share * lam or abs(s[j]) > a.emax):
                    continue
                c1, c2 = content(r, ik, basis, groups, s[j])
                deta = max(abs(c1[key] - c2[key]) for key in c1)
                ab = [absorption(r, ik, b, s[j], P, W) for b in bases]
                lines.append(f'{tag:31s} {x:5.3f} ({k[0]:+.2f},{k[1]:+.2f}) {float(r["eps"][ik]):+5.2f} {lam:6.2f} | '
                             f'{s[j]:+6.2f} {R[j]:5.2f} {c[j] / lam:5.2f} | '
                             + ' '.join(f'{c1.get(g, 0):5.2f}' for g in ['q'] + gnames + ['else'])
                             + f' | {R[j] / V2:5.2f} {deta:6.3f} | ' + ' '.join(f'{v:5.2f}' for v in ab))
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
