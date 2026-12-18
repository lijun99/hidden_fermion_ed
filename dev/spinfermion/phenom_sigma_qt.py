"""Test (iii): phenomenological Sigma_qt (a resonance near mu) with exact doorway statics, against the same resonance put
directly into Sigma_c (spin-fermion model A), twisted 4x4, U = 8t, t' = -0.3t.

Exact chain (energies from mu): G_c^-1 = z - a0 - V^2/(z - a1 - Sigma_qt). Lorentzian pole L(z; w, G) = 1/(z - w + iG).
  B_res     Sigma_qt = b1^2(k) [f L(wr, Gr) + (1-f) L(Wh, 1t)]               4 global params; exact a0, V^2, a1(k), b1^2(k)
  B_resbub  Sigma_qt = b1^2(k) [f L(wr, Gr) + (1-f) doorway bubble shape]    3 params; bubble = T1 one loop, exact lines
  B_flat    B_res with a1, b1^2 replaced by their k-averages                 4 params (ablation: what the k-dependent statics buy)
  A_res     Sigma_c  = V^2 [f L(wr, Gr) + (1-f) L(Wh, Gh)]                    5 params (one more than B_res)
  A_resbub  Sigma_c  = V^2 [f L(wr, Gr) + (1-f) constant-vertex bubble]      3 params (spin-fermion bubble + resonance)
Fit: least squares of the relative G_c(iw) residual (w = 0.05-6t), leave one twist out (train on two twists, test on the
k points of the third). Reported: held-out G_c(iw) error, real-axis A_c error (eta = 0.1t, |w| < 2t), lambda_c(0.3t).

  OMP_NUM_THREADS=1 python dev/spinfermion/phenom_sigma_qt.py      (from the repository root)
"""
import os
import pickle
import sys

import numpy as np
from scipy.optimize import least_squares

import sf_util  # noqa: E402  (paths, results/spinfermion)
ROOT = sf_util.REPO
from analyze_cf import lanczos_measure  # noqa: E402
from analyze_compress_nb import merge_spin0, poles  # noqa: E402
from sf_util import level_poles  # noqa: E402
from sf_util import mu0  # noqa: E402
from analyze_spinq_conv import side_poles, bosons, kindex, TW, DOPS, CF, SF  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_util  # noqa: E402
HERE = sf_util.OUT   # outputs and caches: results/spinfermion
CACHE = os.path.join(HERE, 'phenom_cache.pkl')
OUT = os.path.join(HERE, 'phenom_sigma_qt.txt')  # v2: adds B_mom, A_mom
BIN = 0.005
W0 = 0.3
WN = np.geomspace(0.05, 6.0, 60)
ETA = 0.1
WR = np.linspace(-2.0, 2.0, 201)


def binned(s_, R_):
    ib = np.round(s_ / BIN).astype(np.int64)
    u, inv = np.unique(ib, return_inverse=True)
    Rb = np.bincount(inv, weights=R_)
    sb = np.bincount(inv, weights=R_ * s_) / np.where(Rb > 0, Rb, 1)
    k = Rb > 1e-12
    return sb[k], Rb[k]


def build_cache():
    os.chdir(ROOT)
    data = []
    for x, ctag, stag in DOPS:
        for tw in TW:
            cf, sf = CF.format(tw, ctag), SF.format(tw, stag)
            if not (os.path.exists(cf) and os.path.exists(sf)):
                continue
            r, zb = merge_spin0(cf), np.load(sf)
            if float(r['ritz_gap']) < 0.02:
                continue
            n = float(r['n'])
            mm = (n / 2) * (1 - n / 2)
            ks, eps = r['ks'], r['eps']
            N = len(ks)
            m0 = mu0(n, -0.3)
            ps, B = bosons(zb)
            WS = np.array([B[(ip, 'S')][1].sum() for ip in range(len(ps))])
            WN_ = np.array([4 * B[(ip, 'N')][1].sum() for ip in range(len(ps))])
            el = {ik: side_poles(r, ik) for ik in range(len(ks))}
            for ik in sorted(set(r['ks_m'].tolist()) & set(r['ks_p'].tolist())):
                a, b = lanczos_measure(*poles(r, ik, 'c'))
                if len(b) < 3:
                    continue
                sq, rq = level_poles(a, b, 2)
                js = np.array([kindex(ks, ks[ik] - q) for q in ps])
                ekq = eps[js]
                Wt = WS + WN_ / 4
                ebar = (Wt * ekq).sum() / Wt.sum()
                bub = {}
                for name, v in (('door', ekq - ebar), ('const', np.ones_like(ekq))):
                    S_, R_ = [], []
                    for ip in range(len(ps)):
                        for ch, c2 in (('S', 1.0), ('N', 0.25)):
                            nu, wb = B[(ip, ch)]
                            if ch == 'N':
                                wb = 4 * wb
                            if wb.size == 0:
                                continue
                            g = c2 * v[ip] ** 2 / N / mm
                            for side, sgn in (('m', -1), ('p', 1)):
                                sc, wc = el[js[ip]][side]
                                S_.append((sc[:, None] + sgn * nu[None, :]).ravel())
                                R_.append((g * wc[:, None] * wb[None, :]).ravel())
                    s_, R_ = binned(np.concatenate(S_), np.concatenate(R_))
                    bub[name] = (s_, R_ / R_.sum())                     # shape only, unit weight
                kf = np.abs(np.mod(ks[ik] + np.pi, 2 * np.pi) - np.pi)
                data.append(dict(x=x, tw=tw, k=ks[ik], d=float(eps[ik]) - m0,
                                 ang=float(np.degrees(np.arctan2(min(kf), max(kf)))),
                                 a0=a[0], V2=b[0] ** 2, a1=a[1], b12=b[1] ** 2, sq=sq, rq=rq, bub=bub))
            print(f'cached x={x} tw={tw}', flush=True)
    with open(CACHE, 'wb') as fh:
        pickle.dump(data, fh)
    return data


# ---------- models ----------
def lor(z, w, G):
    return 1.0 / (z - w + 1j * G)


def poles_at(z, s, R):
    return (R[None, :] / (z[:, None] - s[None, :])).sum(1)


def G_exact(q, z):
    return 1 / (z - q['a0'] - q['V2'] / (z - q['a1'] - poles_at(z, q['sq'], q['rq'])))


def sig(p):
    return 1 / (1 + np.exp(-p))


MODELS = {
    # name: (n_params, initial guesses, Sigma_c builder(q, z, p, stats))
    'B_res': 4, 'B_resbub': 3, 'B_flat': 4, 'A_res': 5, 'A_resbub': 3, 'B_mom': 4, 'A_mom': 4,
}
INIT = {
    'B_res': [[0.0, 0.0, np.log(0.3), 3.0], [-1.0, -0.5, np.log(0.2), 4.0], [1.0, 0.5, np.log(0.5), 2.0]],
    'B_resbub': [[0.0, 0.0, np.log(0.3)], [-1.0, -0.5, np.log(0.2)], [1.0, 0.5, np.log(0.5)]],
    'A_res': [[0.0, 0.0, np.log(0.3), 3.0, 0.0], [-1.0, -0.5, np.log(0.2), 5.0, 0.0], [1.0, 0.5, np.log(0.5), 2.0, -1.0]],
    'A_resbub': [[0.0, 0.0, np.log(0.3)], [-1.0, -0.5, np.log(0.2)], [1.0, 0.5, np.log(0.5)]],
}
INIT['B_flat'] = INIT['B_res']
INIT['B_mom'] = [[-1.0, -0.4, np.log(0.2), 0.0], [0.0, -0.3, np.log(0.4), 0.5], [-2.0, -0.6, np.log(0.1), -0.5]]
INIT['A_mom'] = INIT['B_mom']


def G_model(name, q, z, p, st):
    if name in ('B_mom', 'A_mom'):
        # resonance (f, wr, Gr) + rest of width Gh whose position fixes the exact centroid: a2(k) for Sigma_qt (B),
        # a1(k) for Sigma_c (A)
        f, wr, Gr, Gh = sig(p[0]), p[1], np.exp(p[2]), np.exp(p[3])
        cen = q['a2'] if name == 'B_mom' else q['a1']
        Wh = (cen - f * wr) / (1 - f)
        S = f * lor(z, wr, Gr) + (1 - f) * lor(z, Wh, Gh)
        if name == 'B_mom':
            Sc = q['V2'] / (z - q['a1'] - q['b12'] * S)
        else:
            Sc = q['V2'] * S
        return 1 / (z - q['a0'] - Sc), Sc
    if name in ('B_res', 'B_resbub', 'B_flat'):
        f, wr, Gr = sig(p[0]), p[1], np.exp(p[2])
        rest = lor(z, p[3], 1.0) if name != 'B_resbub' else poles_at(z, *q['bub']['door'])
        a1, b12 = (st['a1'], st['b12']) if name == 'B_flat' else (q['a1'], q['b12'])
        Sq = b12 * (f * lor(z, wr, Gr) + (1 - f) * rest)
        Sc = q['V2'] / (z - a1 - Sq)
    else:
        f, wr, Gr = sig(p[0]), p[1], np.exp(p[2])
        rest = lor(z, p[3], np.exp(p[4])) if name == 'A_res' else poles_at(z, *q['bub']['const'])
        Sc = q['V2'] * (f * lor(z, wr, Gr) + (1 - f) * rest)
    return 1 / (z - q['a0'] - Sc), Sc


def Sc_exact(q, z):
    return q['V2'] / (z - q['a1'] - poles_at(z, q['sq'], q['rq']))


def fit(name, train, st):
    zi = 1j * WN
    Gex = [G_exact(q, zi) for q in train]

    def res(p):
        out = []
        for q, ge in zip(train, Gex):
            gm, _ = G_model(name, q, zi, p, st)
            r = (gm - ge) / np.linalg.norm(ge)
            out += [r.real, r.imag]
        return np.concatenate(out)

    best = None
    for p0 in INIT[name]:
        try:
            s = least_squares(res, p0, method='lm', max_nfev=4000)
        except Exception as err:
            print(f'  fit {name}: start {p0} failed: {err!r}', flush=True)
            continue
        if best is None or s.cost < best.cost:
            best = s
    if best is None:
        raise RuntimeError(f'fit {name}: every start failed')
    return best.x


def evaluate(name, q, p, st):
    zi = 1j * WN
    ge = G_exact(q, zi)
    gm, _ = G_model(name, q, zi, p, st)
    eG = np.linalg.norm(gm - ge) / np.linalg.norm(ge)
    zr = WR + 1j * ETA
    Ae = -G_exact(q, zr).imag
    Am = -G_model(name, q, zr, p, st)[0].imag
    eA = np.linalg.norm(Am - Ae) / np.linalg.norm(Ae)
    z0 = np.array([1j * W0])
    lam = -G_model(name, q, z0, p, st)[1].imag[0] / W0
    return eG, eA, lam


def baseline(q):
    zi, zr, z0 = 1j * WN, WR + 1j * ETA, np.array([1j * W0])
    ge, Ae = G_exact(q, zi), -G_exact(q, zr).imag
    out = {}
    for lab, Sq in (('static', lambda z: 0 * z), ('B_door', lambda z: q['b12'] * poles_at(z, *q['bub']['door']))):
        G = lambda z: 1 / (z - q['a0'] - q['V2'] / (z - q['a1'] - Sq(z)))
        Sc = lambda z: q['V2'] / (z - q['a1'] - Sq(z))
        out[lab] = (np.linalg.norm(G(zi) - ge) / np.linalg.norm(ge),
                    np.linalg.norm(-G(zr).imag - Ae) / np.linalg.norm(Ae), -Sc(z0).imag[0] / W0)
    out['lam_ex'] = -Sc_exact(q, z0).imag[0] / W0
    return out


def run(data):
    L = [__doc__.strip().splitlines()[0], '']
    params = {}
    for x, _, _ in DOPS:
        rows = [q for q in data if q['x'] == x]
        if not rows:
            continue
        tws = sorted(set(q['tw'] for q in rows))
        res = {name: [] for name in MODELS}
        for hold in tws:
            train = [q for q in rows if q['tw'] != hold]
            test = [q for q in rows if q['tw'] == hold]
            st = dict(a1=np.mean([q['a1'] for q in train]), b12=np.mean([q['b12'] for q in train]))
            for name in MODELS:
                p = fit(name, train, st)
                params.setdefault((x, name), []).append(p)
                for q in test:
                    res[name].append((q, evaluate(name, q, p, st)))
        base = [(q, baseline(q)) for q in rows]
        groups = (('all k', lambda q: True), ('FS antinode', lambda q: abs(q['d']) < 0.5 and q['ang'] < 15),
                  ('FS off-AN', lambda q: abs(q['d']) < 0.5 and q['ang'] >= 15))
        L.append(f'== x = {x}  ({len(rows)} k, {len(tws)} twists; held-out medians: G(iw) err / A(w) err (lambda_c))')
        for gname, gf in groups:
            sel = [b for q, b in base if gf(q)]
            if not sel:
                continue
            s = f'   {gname:11s} n={len(sel):3d} lam_c exact {np.median([b["lam_ex"] for b in sel]):5.2f} |'
            for lab in ('static', 'B_door'):
                s += f' {lab} {np.median([b[lab][0] for b in sel]):.2f}/{np.median([b[lab][1] for b in sel]):.2f} ({np.median([b[lab][2] for b in sel]):.1f}) |'
            for name in MODELS:
                ev = [e for q, e in res[name] if gf(q)]
                s += (f' {name} {np.median([e[0] for e in ev]):.2f}/{np.median([e[1] for e in ev]):.2f}'
                      f' ({np.median([e[2] for e in ev]):.1f}) |')
            L.append(s)
        for name in MODELS:
            P = np.array(params[(x, name)])
            f, wr, Gr = sig(P[:, 0]), P[:, 1], np.exp(P[:, 2])
            s = f'   params {name:8s} f {fmt(f)}  w_r {fmt(wr)}  G_r {fmt(Gr)}'
            if name.endswith('_mom'):
                L.append(s + f'  G_h {fmt(np.exp(P[:, 3]))}')
                continue
            if P.shape[1] >= 4:
                s += f'  W_h {fmt(P[:, 3])}'
            if P.shape[1] == 5:
                s += f'  G_h {fmt(np.exp(P[:, 4]))}'
            L.append(s)
        L.append('')
    return '\n'.join(L)


def fmt(v):
    return '[' + ' '.join(f'{u:+.2f}' for u in v) + ']'


if __name__ == '__main__':
    if os.path.exists(CACHE):
        with open(CACHE, 'rb') as fh:
            data = pickle.load(fh)
    else:
        data = build_cache()
    for q in data:   # continuum centroid of Sigma_q~ (used by the fits), on both paths
        q['a2'] = (q['rq'] * q['sq']).sum() / q['rq'].sum()
    txt = run(data)
    print(txt)
    with open(OUT, 'w') as fh:
        fh.write(txt + '\n')
