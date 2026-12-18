"""Robust low-energy closure measures for the Mori projection onto a field basis (default {e, d}).

The imaginary-axis slope is a Lorentzian-weighted integral of the self-energy spectral function A_Sigma = -Im Sigma(w + i0)/pi,
  lam(w0) = -Im Sigma(i w0)/w0 = int A_Sigma(e) / (e^2 + w0^2) de,
so at small w0 a single Sigma pole inside a finite-cluster gap (|s| ~ w0) dominates. Measures reported per k:
  lam_c(w0), lam_n(w0)   scalar electron slope; residual slope of the projected Sigma_n on the Omega_eff band nearest E_F
  Lmax(w0)               largest eigenvalue of the residual slope matrix (frame independent, no band choice)
  W_c(Lam), W_n(Lam)     Sigma spectral weight in |w| < Lam: scalar electron vs the projected Sigma_n on the same band v
                         (the trace is not used: the frame direction orthogonal to c is incoherent by construction),
                         (1/pi) int_{-Lam}^{Lam} -Im Sigma(w + i eta) dw with eta small (pole weights; no 1/s^2 factor)
Ratios W_n/W_c and lam_n/lam_c: ~0 if the basis absorbs the low-energy self-energy, ~1 (or more) if not.
  python python/analyze_closure.py results/ed2d_scan/*.npz [--basis e,d] [--w0 0.3] [--lam 0.5 1.0] [--out FILE] [--perk]
"""
import argparse

import numpy as np

from analyze_compress_nb import GkN, merge_spin0, poles

_trap = getattr(np, "trapezoid", None) or np.trapz


def frame(g, cut=1e-6):
    S, M1 = g.moment(0), g.moment(1)
    sv, U = np.linalg.eigh(S)
    keep = sv > cut * sv.max()
    Sih = U[:, keep] / np.sqrt(sv[keep])
    return Sih, Sih.T @ M1 @ Sih


def sigma_n(g, Sih, Om, z):
    """Projected self-energy matrix at complex z (array of z allowed)."""
    z = np.atleast_1d(z)
    Gz = g.matrix(lambda P, W: (W[None, :] / (z[:, None] - P[None, :])).sum(1))   # (n, n, nz)
    out = np.empty((Om.shape[0], Om.shape[0], len(z)), dtype=complex)
    for i, zz in enumerate(z):
        Gr = Sih.T @ Gz[:, :, i] @ Sih
        out[:, :, i] = zz * np.eye(len(Om)) - Om - np.linalg.inv(Gr)
    return out


def sigma_c(P, W, z):
    z = np.atleast_1d(z)
    W = W / W.sum()
    G = (W[None, :] / (z[:, None] - P[None, :])).sum(1)
    return z - (W * P).sum() - 1 / G


def measures(r, ik, basis, w0, lams, eta=0.02, dw=0.002, band='nearest', win=1.0):
    """band='nearest': the Omega_eff band nearest E_F. band='cmax': among bands with |eps| < win, the one with the largest
    electron content |<v|c>|^2 / <c|c> (falls back to nearest) -- robust when extra fields add incoherent bands near E_F."""
    g = GkN(r, ik, basis)
    Sih, Om = frame(g)
    P, W = poles(r, ik, 'c')
    # imaginary-axis slopes
    Sn = sigma_n(g, Sih, Om, 1j * w0)[:, :, 0]
    L = -(Sn.imag + Sn.imag.T) / 2 / w0
    ev, V = np.linalg.eigh(Om + (Sn.real + Sn.real.T) / 2)
    j = int(np.argmin(np.abs(ev)))
    if band == 'cmax':
        S = g.moment(0)
        uc = np.array([1.0 if a in ('e', 'd') else 0.0 for a in basis])
        cc = (V.T @ (Sih.T @ S @ uc)) ** 2 / (uc @ S @ uc)
        ok = np.abs(ev) < win
        if ok.any():
            j = int(np.flatnonzero(ok)[np.argmax(cc[ok])])
    v = V[:, j]
    lam_c = float(-sigma_c(P, W, 1j * w0)[0].imag / w0)
    out = dict(lam_c=lam_c, lam_n=float(v @ L @ v), Lmax=float(np.linalg.eigvalsh(L)[-1]))
    # window weights
    Lm = max(lams)
    w = np.arange(-Lm, Lm + dw / 2, dw)
    Ac = -sigma_c(P, W, w + 1j * eta).imag / np.pi
    Sw = sigma_n(g, Sih, Om, w + 1j * eta)
    An = -np.einsum('i,ijk,j->k', v, Sw, v).imag / np.pi           # quasiparticle direction of the frame
    for lam in lams:
        m = np.abs(w) <= lam
        out[f'Wc{lam:g}'] = float(_trap(Ac[m], w[m]))
        out[f'Wn{lam:g}'] = float(_trap(An[m], w[m]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--basis', default='e,d')
    p.add_argument('--w0', type=float, default=0.3)
    p.add_argument('--lam', type=float, nargs='+', default=[0.5, 1.0])
    p.add_argument('--band', choices=['nearest', 'cmax'], default='nearest')
    p.add_argument('--perk', action='store_true', help='print every k, not only the per-run summary')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    basis = tuple(a.basis.split(','))
    L0 = a.lam[0]
    lines = [__doc__.strip().splitlines()[0], f'basis {"+".join(basis)}, w0 = {a.w0:g}, window Lam = {a.lam}', '',
             f'{"run":34s} {"x":>6s} | {"med lam_n/lam_c":>15s} {"med Lmax/lam_c":>14s} {"med Wn/Wc":>9s} | '
             f'{"AN lam_c":>8s} {"lam_n":>6s} {"Wc":>6s} {"Wn":>6s} | {"sum Wc":>7s} {"sum Wn":>7s}  (W at Lam = {L0:g})']
    perk = []
    for fn in sorted(a.files):
        r = merge_spin0(fn)
        if r is None:
            continue
        if not all(any(f'P_m_0_{x}_{t}' in r for t in ('cos', 'exp')) for x in basis):
            continue
        rows = []
        for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
            k = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            m = measures(r, ik, basis, a.w0, a.lam, band=a.band)
            dan = min(np.hypot(abs(k[0]) - 1, k[1]), np.hypot(k[0], abs(k[1]) - 1))
            rows.append((k, dan, m))
            perk.append(f'{fn.split("/")[-1][:34]:34s} ({k[0]:+.2f},{k[1]:+.2f}) eps={float(r["eps"][ik]):+5.2f} '
                        + ' '.join(f'{key}={val:.3f}' for key, val in m.items()))
        get = lambda key: np.array([x[2][key] for x in rows])
        lc, ln, lmx = get('lam_c'), get('lam_n'), get('Lmax')
        Wc, Wn = get(f'Wc{L0:g}'), get(f'Wn{L0:g}')
        an = min(rows, key=lambda x: x[1])[2]
        x = 1 - float(r['n'])
        tag = (f"{len(r['ks'])}s {'tw' if bool(r['twisted']) else 'bc' + ''.join('%+d' % b for b in r['bc'])} "
               f"U{float(r['U']):g} t'{float(r.get('tp', 0.0)):g} {'4x4' if fn.split('/')[-1].startswith('L1_4_0_L2_0_4') else 'sh' if fn.split('/')[-1].startswith('L1_4_1') else ''}")
        lines.append(f'{tag:34s} {x:6.3f} | {np.median(ln / lc):15.2f} {np.median(lmx / lc):14.2f} '
                     f'{np.median(Wn / np.maximum(Wc, 1e-12)):9.2f} | {an["lam_c"]:8.2f} {an["lam_n"]:6.2f} '
                     f'{an[f"Wc{L0:g}"]:6.2f} {an[f"Wn{L0:g}"]:6.2f} | {Wc.sum():7.2f} {Wn.sum():7.2f}')
    txt = '\n'.join(lines + (['', 'per k:'] + perk if a.perk else []))
    print(txt)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt + '\n')


if __name__ == '__main__':
    main()
