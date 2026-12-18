"""Spin-fluctuation self-energies in the forms used in practice, against the exact Sigma_c and the hidden-fermion chain.

Companion to analyze_sf_vs_q.py (which builds the bubble from the exact A_c and the exact boson spectra). Here the electron
line is the free band G0 (filled to the cluster density, open shell fractionally occupied, energies from its own Fermi level):

  G0 x exact B   phenomenological spin-fermion form: bare electrons coupled to the exact spin (or charge) spectrum
                 B(p, nu) of the cluster; coupling g fitted, or fixed by the sum rule (weight V^2 per k).
  TPSC           Vilk-Tremblay two-particle self-consistent form, Sigma - Sigma_inf = (U/8) (1/N) sum_q
                 [3 U_sp chi_sp(q) + U_ch chi_ch(q)] x G0(k+q), with chi_sp = chi0/(1 - U_sp chi0/2), chi_ch = chi0/(1 + U_ch chi0/2),
                 chi0 the T=0 Lindhard function of the cluster, and U_sp, U_ch fixed by the exact local sum rules
                 (1/N) sum_q S_m(q) = n - 2D, (1/N) sum_q S_ch(q) = n + 2D - n^2 (taken from the exact cluster spectra, i.e.
                 TPSC with the exact double occupancy). No free parameter; a fitted overall scale is also reported.
and, for each bubble Pi, the chain V^2/(z - eps_qt - g'^2 Pi) with g' fitted.

chi0 and the RPA forms are exact pole sums (secular equation in nu^2), not broadened. Units: B weights are
<O_q O_-q>/N; spin chi in m = n_up - n_dn units (S_m = 4 S^zz).
  python python/analyze_sf_variants.py results/ed2d_spq/*.npz [--bin 0.01]
"""
import argparse

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import fftconvolve

from analyze_sf_vs_q import WGRID, W0, boson, exact_parts, kindex, stieltjes
from analyze_compress_nb import poles

HI = 40.0


def grid(dw):
    n = int(round(HI / dw))
    edges = dw * np.arange(-n, n + 1)
    return edges, (edges[:-1] + edges[1:]) / 2, np.arange(-dw / 2, HI, dw)


def conv(ks, ps, N, Ak, Bp, nb):
    """Pi(k)[bin] = (1/N) sum_p [A^-(k+p) (x) B_rm(p) mirrored + A^+(k+p) (x) B_ad(-p)]."""
    H = np.zeros((len(ks), nb))
    for ik, k in enumerate(ks):
        for ip, p in enumerate(ps):
            hm, hp = Ak[kindex(ks, k + p)]
            bm, bp = Bp[('rm', ip)], Bp[('ad', kindex(ps, -p))]
            cm = fftconvolve(hm[::-1], bm)[:nb][::-1]
            cp = fftconvolve(hp, bp)[:nb]
            H[ik] += (cm + cp) / N
    return H


def free_occ(eps, nsig):
    """T=0 occupations per spin for nsig electrons per spin (may be fractional), open shell shared equally; returns f, mu0."""
    order = np.argsort(eps)
    e = eps[order]
    shells = np.split(np.arange(len(e)), np.where(np.diff(e) > 1e-9)[0] + 1)
    f = np.zeros(len(e))
    left = nsig
    mu0 = e[-1]
    for sh in shells:
        take = min(left, len(sh))
        f[order[sh]] = take / len(sh)
        if take > 0:
            mu0 = e[sh[0]]
        left -= take
        if left <= 1e-12:
            break
    return f, mu0


def g0_bins(eps, f, mu0, edges, dw):
    Ak = {}
    for ik, (e, fk) in enumerate(zip(eps, f)):
        hm, hp = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
        x = e - mu0
        xm = min(x, -dw / 2) if abs(x) < 1e-9 else x       # open shell sits at mu0: removal just below, addition just above
        xp = max(x, dw / 2) if abs(x) < 1e-9 else x
        if fk > 0:
            hm += np.histogram([xm], bins=edges, weights=[fk])[0]
        if fk < 1:
            hp += np.histogram([xp], bins=edges, weights=[1 - fk])[0]
        Ak[ik] = (hm, hp)
    return Ak


def lindhard(ks, ps, eps, f):
    """Per q: distinct excitation energies Delta_j > 0 and weights W_j of chi0 (m = n_up - n_dn channel, both spins)."""
    N = len(ks)
    out = []
    for p in ps:
        D, W = [], []
        for ik, k in enumerate(ks):
            jq = kindex(ks, k + p)
            d = eps[jq] - eps[ik]
            w = f[ik] * (1 - f[jq])
            if d > 1e-9 and w > 1e-14:
                D.append(d)
                W.append(2 * w / N)
        D, W = np.array(D), np.array(W)
        if len(D):
            o = np.argsort(D)
            D, W = D[o], W[o]
            grp = np.concatenate([[0], np.cumsum(np.diff(D) > 1e-8)])
            D = np.array([D[grp == g].mean() for g in range(grp[-1] + 1)])
            W = np.array([W[grp == g].sum() for g in range(grp[-1] + 1)])
        out.append((D, W))
    return out


def rpa_poles(D, W, U, sign):
    """Poles nu_r > 0 and weights R_r of chi = chi0/(1 - sign U chi0/2), chi0(nu) = sum_j 2 W_j D_j/(D_j^2 - nu^2).
    sign=+1: spin channel (needs U < 2/chi0(0)); sign=-1: charge channel."""
    if len(D) == 0:
        return np.zeros(0), np.zeros(0)
    if U == 0:
        return D.copy(), W.copy()
    c = 2 * W * D
    chi0 = lambda x: np.sum(c / (D ** 2 - x))
    f = lambda x: 1 - sign * 0.5 * U * chi0(x)
    fp = lambda x: -sign * 0.5 * U * np.sum(c / (D ** 2 - x) ** 2)
    X = D ** 2
    br = []
    tiny = lambda a: a * 1e-12 + 1e-14
    if sign > 0:
        br.append((0.0, X[0] - tiny(X[0])))
    for j in range(len(X) - 1):
        br.append((X[j] + tiny(X[j]), X[j + 1] - tiny(X[j + 1])))
    if sign < 0:
        br.append((X[-1] + tiny(X[-1]), X[-1] + U * np.sum(c) + 1.0))
    nu, R = [], []
    for a, b in br:
        fa, fb = f(a), f(b)
        if fa * fb > 0:
            continue
        x = brentq(f, a, b, xtol=1e-15, rtol=1e-14, maxiter=500)
        v = np.sqrt(x)
        nu.append(v)
        R.append(-chi0(x) / (2 * v * fp(x)))
    return np.array(nu), np.array(R)


def solve_u(lind, target, sign):
    """U such that (1/N) sum_q (total RPA weight) = target."""
    Nq = len(lind)
    wt = lambda U: sum(rpa_poles(D, W, U, sign)[1].sum() for D, W in lind) / Nq
    if sign > 0:
        chi00 = max(np.sum(2 * W / D) if len(D) else 0.0 for D, W in lind)
        hi = 2 / chi00 * (1 - 1e-10)
        if wt(hi) < target:
            return hi, wt(hi)
        U = brentq(lambda u: wt(u) - target, 0.0, hi, xtol=1e-10)
    else:
        if wt(0.0) < target:
            return 0.0, wt(0.0)
        U = brentq(lambda u: wt(u) - target, 0.0, 1e5, xtol=1e-10)
    return U, wt(U)


def boson_bins(nu_R_per_q, bedges):
    return [np.histogram(nu, bins=bedges, weights=R)[0] for nu, R in nu_R_per_q]


def analyze(fn, dw):
    r = dict(np.load(fn))
    ks, ps, N = r['ks'], r['pgrid'], int(r['N'])
    eps = np.asarray(r['eps'], float)
    n, U = float(r['n']), float(r['U'])
    edges, cen, bedges = grid(dw)
    nb = len(cen)
    Z = np.concatenate([1j * WGRID, [1j * W0]])
    ng = len(WGRID)
    ex = [exact_parts(r, ik, Z) for ik in range(len(ks))]
    a0 = np.array([e['a0'] for e in ex])[:, None]
    V2 = np.array([e['V2'] for e in ex])[:, None]
    eq = np.array([e['eq'] for e in ex])[:, None]
    Sx = np.array([e['sig'] for e in ex])
    Gx = 1 / (Z[None, :] - a0 - Sx)
    lam_x = -Sx[:, -1].imag / W0
    hot = int(np.argmax(lam_x))
    nG = np.sum(np.abs(Gx[:, :ng]) ** 2)

    def relG(S):
        G = 1 / (Z[None, :] - a0 - S)
        return np.sqrt(np.sum(np.abs(G[:, :ng] - Gx[:, :ng]) ** 2) / nG)

    def show(name, par, S):
        medS = np.median(np.sqrt(np.sum(np.abs(S[:, :ng] - Sx[:, :ng]) ** 2, axis=1) / np.sum(np.abs(Sx[:, :ng]) ** 2, axis=1)))
        lam = -S[:, -1].imag / W0
        print(f'  {name:34s} {par:>10s} {relG(S):6.3f} {medS:6.3f} {np.median(lam / lam_x):7.2f} {lam[hot] / lam_x[hot]:7.2f}')

    def fit(fun):
        o = minimize_scalar(lambda lg: relG(fun(np.exp(lg))), bounds=(-8, 10), method='bounded')
        return np.exp(o.x)

    def stl(H):
        return np.array([stieltjes(cen, H[i], Z) for i in range(len(ks))]), H.sum(axis=1)[:, None]

    # free band: occupations and Lindhard poles
    f, mu0 = free_occ(eps, n * N / 2)
    Ak0 = g0_bins(eps, f, mu0, edges, dw)
    lind = lindhard(ks, ps, eps, f)
    # exact boson spectra (for G0 x exact B), and exact local sum rules
    def bexact(names_rm, names_ad):
        Bp = {}
        for ip in range(len(ps)):
            for side, names in (('rm', names_rm), ('ad', names_ad)):
                Pb = np.concatenate([boson(r, o, ip)[0] for o in names])
                Wb = np.concatenate([boson(r, o, ip)[1] for o in names])
                Bp[(side, ip)] = np.histogram(Pb, bins=bedges, weights=Wb)[0]
        return Bp
    Sm_loc = 4 * np.mean([boson(r, 'Sz', ip)[1].sum() for ip in range(len(ps))])
    Sch_loc = np.mean([boson(r, 'N', ip)[1].sum() for ip in range(len(ps))])
    Dd = (Sch_loc - Sm_loc + n * n) / 4                     # (n+2D-n^2) - (n-2D) = 4D - n^2
    Usp, wsp = solve_u(lind, Sm_loc, +1)
    Uch, wch = solve_u(lind, Sch_loc, -1)
    chi00 = max(np.sum(2 * W / D) if len(D) else 0.0 for D, W in lind)
    sp = [rpa_poles(D, W, Usp, +1) for D, W in lind]
    chg = [rpa_poles(D, W, Uch, -1) for D, W in lind]
    bsp, bch = boson_bins(sp, bedges), boson_bins(chg, bedges)
    Bt = {(s, ip): (U / 8) * (3 * Usp * bsp[ip] + Uch * bch[ip]) for ip in range(len(ps)) for s in ('rm', 'ad')}
    Bs = {(s, ip): bsp[ip] for ip in range(len(ps)) for s in ('rm', 'ad')}
    Pi_t, w_t = stl(conv(ks, ps, N, Ak0, Bt, nb))
    Pi_s, w_s = stl(conv(ks, ps, N, Ak0, Bs, nb))
    Pi_gx, w_gx = stl(conv(ks, ps, N, Ak0, bexact(('Sz', 'Sm'), ('Sz', 'Sp')), nb))
    # TPSC spin-fluctuation peak: soft mode at the q of largest static chi_sp
    chis = [np.sum(2 * R / nu) if len(nu) else 0 for nu, R in sp]
    iq = int(np.argmax(chis))
    qpk = np.mod(ps[iq] / np.pi + 1, 2) - 1
    nupk = sp[iq][0][np.argmax(sp[iq][1])] if len(sp[iq][0]) else np.nan

    x = 1 - n
    tag = fn.split('/')[-1].replace('_tAA1_tAB1_tBB1', '')
    kh = np.mod(ks[hot] / np.pi + 1, 2) - 1
    print(f'{tag}  x={x:.3f}  exact lam median {np.median(lam_x):.2f}, hottest k/pi=({kh[0]:+.2f},{kh[1]:+.2f}) lam {lam_x[hot]:.2f}')
    print(f'  free band: mu0={mu0:+.3f}, open-shell f={np.unique(np.round(f[(f > 0) & (f < 1)], 3))}; exact D={Dd:.4f}, '
          f'n-2D={Sm_loc:.4f}, n+2D-n^2={Sch_loc:.4f}')
    print(f'  TPSC: U_sp={Usp:.3f} (U_sp/U_crit={Usp * chi00 / 2:.4f}, sum rule {wsp:.4f}), U_ch={Uch:.3f} (sum rule {wch:.4f}); '
          f'chi_sp peak q/pi=({qpk[0]:+.2f},{qpk[1]:+.2f}) chi={chis[iq]:.2f}, main mode nu={nupk:.3f}')
    print(f'  1/z weight: TPSC {np.median(w_t):.2f} vs exact V^2 {np.median(V2):.2f} (U^2 n/2(1-n/2) = {U * U * n / 2 * (1 - n / 2):.2f})')
    print(f'  {"model":34s} {"coupling":>10s} {"relG":>6s} {"medS":>6s} {"lam med":>7s} {"lam hot":>7s}')
    show('HI: static q~', '-', V2 / (Z[None, :] - eq))
    show('TPSC (no parameter)', '-', Pi_t)
    s = fit(lambda g: g * Pi_t)
    show('TPSC x fitted scale', f'{s:.3g}', s * Pi_t)
    g = fit(lambda g: V2 / (Z[None, :] - eq - g * Pi_s))
    show('chain, TPSC chi_sp x G0 fitted', f'{g:.3g}', V2 / (Z[None, :] - eq - g * Pi_s))
    show('G0 x exact B_spin, sum rule V^2', '-', (V2 / w_gx) * Pi_gx)
    g = fit(lambda g: g * Pi_gx)
    show('G0 x exact B_spin, fitted', f'{g / np.median(V2 / w_gx):.3g}V2', g * Pi_gx)
    g = fit(lambda g: V2 / (Z[None, :] - eq - g * Pi_gx))
    show('chain, G0 x exact B_spin fitted', f'{g:.3g}', V2 / (Z[None, :] - eq - g * Pi_gx))
    print(flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--bin', type=float, default=0.01)
    a = ap.parse_args()
    for fn in a.files:
        analyze(fn, a.bin)


if __name__ == '__main__':
    main()
