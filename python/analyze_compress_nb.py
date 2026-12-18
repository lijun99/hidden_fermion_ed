"""Compression test with n fields: does adding neighbour-dressed fields absorb the low-energy renormalisation?

Field basis (ed2d.FIELDS): e, d (on-site), xo = c_j <2 n_{j+delta, sbar} - 1>_delta, xs = c_j <2 n_{j+delta, s} - 1>_delta.
G_ab(k, z) from the stored diagonal spectra by polarisation, G_ab = (G_{a+b} - G_a - G_b)/2 (real cos/sin seeds; e+d is 'c').
Mori projection onto span{fields}: S = M0, Omega = S^{-1/2} M1 S^{-1/2} (directions with S eigenvalue < cut dropped),
Sigma_n(z) = z - Omega - S^{1/2} G(z)^{-1} S^{1/2}. Low-frequency slope on the imaginary axis (w0 = 0.02):
Lambda = -Im Sigma_n(i w0)/w0, projected on the band of Omega_eff = Omega + Re Sigma_n(i w0) nearest the Fermi level (lam_low).
Scalar reference: lam_c = -Im Sigma_c(i w0)/w0 = 1/Z_c - 1.
Where the q spectrum exists, G_ed via c is checked against G_ed via q (ged_err; python/check_ged.py reports it per run).
  python python/analyze_compress_nb.py results/ed2d_nb/*.npz [--bases e,d e,d,xo e,d,xs e,d,xo,xs]
"""
import argparse

import numpy as np

PAIR = {('e', 'd'): 'c', ('d', 'e'): 'c'}


def poles(r, ik, kind):
    E0, mu = float(r['E0']), float(r['mu'])
    P, W = [], []
    for side, sgn in (('m', -1), ('p', 1)):
        for t in ('cos', 'sin', 'exp'):
            key = f'P_{side}_{ik}_{kind}_{t}'
            if key in r:
                P.append(sgn * (r[key] - E0) - mu)
                W.append(r[f'W_{side}_{ik}_{kind}_{t}'])
    return np.concatenate(P), np.concatenate(W)


def ged_routes(r, ik, fn):
    """G_ed by the two polarization routes, (via c, via q), for a linear functional fn(P, W) of the spectra.
    c = e + d gives G_ed = (G_c - G_ee - G_dd)/2; q = d - e gives G_ed = (G_ee + G_dd - G_q)/2. The two agree exactly in
    the model; with separate Lanczos runs per field they differ by the Ritz resolution. None if the c, q, e or d spectrum
    is missing at ik."""
    if not all(any(f'P_{s}_{ik}_{x}_{t}' in r for s in ('m', 'p') for t in ('cos', 'sin', 'exp')) for x in 'cqed'):
        return None
    f = {x: fn(*poles(r, ik, x)) for x in 'cqed'}
    return (f['c'] - f['e'] - f['d']) / 2, (f['e'] + f['d'] - f['q']) / 2


def ged_err(r, ik, fn):
    """Relative two-route discrepancy of G_ed, max |via c - via q| / max(|G_ee| + |G_dd|) over the values fn returns
    (a scalar or an array, e.g. a frequency grid); None without the four spectra."""
    g = ged_routes(r, ik, fn)
    if g is None:
        return None
    scale = np.max(np.abs(fn(*poles(r, ik, 'e'))) + np.abs(fn(*poles(r, ik, 'd'))))
    return float(np.max(np.abs(g[0] - g[1])) / scale) if scale > 0 else 0.0


GED_TOL = 0.02   # flag G_ed(i w0) two-route discrepancies above this


class GkN:
    def __init__(self, r, ik, basis):
        self.r, self.ik = r, ik
        self.basis = basis
        names = set(basis) | {PAIR.get((a, b), f'{a}+{b}') for i, a in enumerate(basis) for b in basis[i + 1:]}
        self.p = {k: poles(r, ik, k) for k in names}

    def _f(self, kind, fn):
        P, W = self.p[kind]
        return fn(P, W)

    def matrix(self, fn):
        n = len(self.basis)
        d = {a: self._f(a, fn) for a in self.basis}
        M = np.zeros((n, n) + np.shape(d[self.basis[0]]), dtype=np.result_type(d[self.basis[0]], float))
        for i, a in enumerate(self.basis):
            M[i, i] = d[a]
            for j, b in enumerate(self.basis[i + 1:], i + 1):
                M[i, j] = M[j, i] = (self._f(PAIR.get((a, b), f'{a}+{b}'), fn) - d[a] - d[b]) / 2
        return M

    def moment(self, n):
        return self.matrix(lambda P, W: (W * P ** n).sum())

    def G(self, z):
        return self.matrix(lambda P, W: (W / (z - P)).sum())


def mori(g, w0=0.02, cut=1e-6):
    S, M1 = g.moment(0), g.moment(1)
    sv, U = np.linalg.eigh(S)
    keep = sv > cut * sv.max()
    U, sv = U[:, keep], sv[keep]
    Sih = U / np.sqrt(sv)
    Om = Sih.T @ M1 @ Sih
    z = 1j * w0
    G = g.G(z)
    # resolvent in the orthonormal frame of the kept directions
    Gr = Sih.T @ G @ Sih
    Sig = z * np.eye(len(sv)) - Om - np.linalg.inv(Gr)
    L = -(Sig.imag + Sig.imag.T) / 2 / w0
    Oe = Om + (Sig.real + Sig.real.T) / 2
    ev, V = np.linalg.eigh(Oe)
    j = int(np.argmin(np.abs(ev)))
    v = V[:, j]
    # G_ed enters by polarization through c; where the q spectrum exists, record its two-route discrepancy at z
    ged = ged_err(g.r, g.ik, lambda P, W: (W / (z - P)).sum()) if {'e', 'd'} <= set(g.basis) else None
    return dict(rank=int(keep.sum()), Scond=sv.min() / sv.max(), lam_low=float(v @ L @ v), band=float(ev[j]),
                Lmax=float(np.linalg.eigvalsh(L)[-1]), ged_err=ged)


def scalar_c(r, ik, w0=0.02):
    P, W = poles(r, ik, 'c')
    z = 1j * w0
    Sig = z - (W * P).sum() - 1 / (W / (z - P)).sum()
    return float(-Sig.imag / w0)


def merge_spin0(fn):
    """Load fn; for a spin0 run (ed2d.py --spin0, N_up != N_dn) merge it with its (N_dn, N_up) partner: poles concatenated,
    weights halved (global spin flip: G_dn(a, b) = G_up(b, a)). Returns None for the N_up < N_dn member (merged with the other)."""
    r = dict(np.load(fn))
    if not bool(r.get('spin0', False)):
        return r
    a, b = int(r['nup']), int(r['ndn'])
    if a < b:
        return None
    partner = fn.replace(f'_n{a}_{b}_s0', f'_n{b}_{a}_s0')
    q = dict(np.load(partner))
    for key in r:
        if key.startswith('P_'):
            r[key] = np.concatenate([r[key], q[key]])
        elif key.startswith('W_'):
            r[key] = np.concatenate([r[key], q[key]]) / 2
    for side in ('m', 'p'):
        r[f'E0_{side}'] = min(float(r[f'E0_{side}']), float(q[f'E0_{side}']))
    r['mu'] = (r['E0_p'] - r['E0_m']) / 2
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--bases', nargs='+', default=['e,d', 'e,d,xo', 'e,d,xs', 'e,d,xo,xs'])
    p.add_argument('--out', default=None)
    a = p.parse_args()
    bases = [tuple(b.split(',')) for b in a.bases]
    lines = [__doc__.strip().splitlines()[0],
             f'{"run":>34s} {"n":>5s} {"k/pi":>10s} {"eps":>5s} {"lam_c":>9s} ' + ' '.join(f'{"+".join(b):>11s}' for b in bases)
             + '   (lam_low per basis; S rank)']
    ged, nged = [], 0
    for fn in a.files:
        r = merge_spin0(fn)
        if r is None:
            continue
        both = sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist()))
        for ik in both:
            k = np.round(r['ks'][ik] / np.pi, 2)
            have = all(any(f'P_m_{ik}_{x}_{t}' in r for t in ('cos', 'exp')) for b in bases for x in b)
            if not have:
                continue
            row = []
            for b in bases:
                m = mori(GkN(r, ik, b))
                if b == bases[0] and m['ged_err'] is not None:
                    nged += 1
                    if m['ged_err'] > GED_TOL:
                        ged.append(f'{fn.split("/")[-1]} k={ik} {m["ged_err"]:.3f}')
                row.append(f'{m["lam_low"]:8.3f}({m["rank"]})')
            tag = fn.split('/')[-1].replace('_tAA1', '').replace('.npz', '')[:34]
            lines.append(f'{tag:>34s} {float(r["n"]):5.3f} {f"({k[0]:g},{k[1]:g})":>10s} {float(r["eps"][ik]):+5.1f} '
                         f'{scalar_c(r, ik):9.3f} ' + ' '.join(row))
    lines.append(f'G_ed two-route check (via c vs via q, at i w0, relative): {nged} k-points with a q spectrum, '
                 f'{len(ged)} above {GED_TOL}' + (': ' + '; '.join(ged) if ged else ''))
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
