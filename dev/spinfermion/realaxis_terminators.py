"""Real-axis and near-mu check of the chain terminators of level_bubble.py: does the spin-fluctuation bubble's k-structure beat
a featureless terminator where the pseudogap lives?

Same 11 twisted 4x4 clusters (U = 8t, t' = -0.3t) and terminators as level_bubble.py, at levels 1 (Sigma_q~) and 2 (Sigma_xi2),
plus level 4 with the exact-moment Lorentzian and the SU(2) composite closure (rank 32) as references. Measures, per cluster:
  eA     relative error of A_c(k, w) = -Im G_c(k, w + i eta)/pi, eta = 0.1t, over all k and |w| < 2t (rewards smooth spectra:
         a model with discrete poles slightly misplaced scores worse than a broad one)
  eA05   the same over |w| < 0.5t
  lam    median over k of |ln(lam_c / lam_c^ex)|, lam_c = -Im Sigma_c(i w0)/w0, w0 = 0.3t; lams the signed median
  pole   at the k where the exact -Im Sigma_c(w + i eta) has a peak above PSTRONG in |w| < 1.5t (the near-mu pole of Sigma_c):
         fraction of those k where the model's strongest peak in the same window lies within 0.25t of it with a height within
         a factor 2; and the median |shift| of the peak position.
-> results/spinfermion/realaxis_terminators.txt"""
import os
import pickle
import sys

import numpy as np
from scipy.special import wofz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_util  # noqa: E402
from analyze_cf import lanczos_measure  # noqa: E402

ETA = 0.1
W = np.linspace(-2.0, 2.0, 401)
ZR = W + 1j * ETA
LO = np.abs(W) < 0.5
WP = np.abs(W) < 1.5
W0 = 0.3
PSTRONG = 2.0
rows = pickle.load(open(os.path.join(sf_util.OUT, 'composite_su2.pkl'), 'rb'))
cache = pickle.load(open(os.path.join(sf_util.OUT, 'phenom_cache.pkl'), 'rb'))


def poles(z, s, R):
    return (R[None] / (z[:, None] - s[None])).sum(1)


def term(kind, z, a_, b_, bub, loc):
    if kind == 'static':
        return 0 * z
    if kind in ('const', 'door'):
        s, R = bub[kind]
        return poles(z, s, R / R.sum())
    if kind == 'loc':
        return poles(z, *loc)
    if kind == 'mom':
        return 1 / (z - a_ + 1j * b_)
    if kind == 'gau':
        return -1j * np.sqrt(np.pi) / (np.sqrt(2) * b_) * wofz((z - a_) / (np.sqrt(2) * b_))
    raise ValueError(kind)


def sigma_q(z, ex, a, b, n, kind, bub, loc):
    """Sigma_q~ with exact levels down to n and the terminator replacing G_xi(n+1); a[n-1], b[n-1] its exact center, width."""
    S = term(kind, z, a[n - 1] if n - 1 < len(a) else 0.0, b[n - 1] if n - 1 < len(b) else 1.0, bub, loc)
    for j in range(n - 2, -1, -1):
        S = 1 / (z - a[j] - b[j] ** 2 * S)
    return ex['rq'].sum() * S


def sigma_c(z, m, Sq):
    return m['V2'] / (z - m['a1'] - Sq)


def peak(sig):
    v = -sig.imag[WP]
    i = int(np.argmax(v))
    return W[WP][i], v[i]


MODELS = [(n, k) for n in (1, 2) for k in ('static', 'const', 'door', 'loc', 'mom', 'gau')] + [(4, 'mom'), (0, 'su2')]
NAME = {m: ('su2 (rank 32)' if m[1] == 'su2' else f'{m[0]}:{m[1]}') for m in MODELS}
out = []
for x, tw in sorted({(r['x'], r['tw']) for r in rows}, key=lambda u: (eval(u[0]), u[1])):
    items = []
    for r in [r for r in rows if r['x'] == x and r['tw'] == tw]:
        q = [c for c in cache if c['x'] == x and c['tw'] == tw and np.allclose(c['k'], r['k'])]
        if q:
            items.append((r, q[0]['bub']))
    if not items:
        continue
    sl = np.concatenate([bub['const'][0] for _, bub in items])
    Rl = np.concatenate([bub['const'][1] / bub['const'][1].sum() for _, bub in items]) / len(items)
    loc = (sl, Rl)
    acc = {m: dict(A=[], lam=[], lams=[], hit=[], shift=[]) for m in MODELS}
    Aex = []
    nstrong = 0
    for r, bub in items:
        ex = r['ex']
        a, b = lanczos_measure(ex['sq'], ex['rq'] / ex['rq'].sum())
        Sx = sigma_c(ZR, ex, poles(ZR, ex['sq'], ex['rq']))
        Gx = 1 / (ZR - ex['a0'] - Sx)
        Aex.append(-Gx.imag / np.pi)
        lx = -sigma_c(np.array([1j * W0]), ex, poles(np.array([1j * W0]), ex['sq'], ex['rq'])).imag[0] / W0
        px, hx = peak(Sx)
        strong = hx > PSTRONG
        nstrong += strong
        for m in MODELS:
            n, kind = m
            if kind == 'su2':
                mm = r['res']['su2']
                Sm = sigma_c(ZR, mm, poles(ZR, mm['sq'], mm['rq']))
                Gm = 1 / (ZR - mm['a0'] - Sm)
                lm = -sigma_c(np.array([1j * W0]), mm, poles(np.array([1j * W0]), mm['sq'], mm['rq'])).imag[0] / W0
            else:
                Sm = sigma_c(ZR, ex, sigma_q(ZR, ex, a, b, n, kind, bub, loc))
                Gm = 1 / (ZR - ex['a0'] - Sm)
                z0 = np.array([1j * W0])
                lm = -sigma_c(z0, ex, sigma_q(z0, ex, a, b, n, kind, bub, loc)).imag[0] / W0
            acc[m]['A'].append(-Gm.imag / np.pi)
            acc[m]['lam'].append(abs(np.log(max(lm, 1e-6) / lx)))
            acc[m]['lams'].append(np.log(max(lm, 1e-6) / lx))
            if strong:
                pm, hm = peak(Sm)
                acc[m]['hit'].append(abs(pm - px) < 0.25 and 0.5 < hm / hx < 2)
                acc[m]['shift'].append(abs(pm - px))
    Aex = np.array(Aex)
    e = dict(nk=len(items), nstrong=nstrong)
    for m in MODELS:
        Am = np.array(acc[m]['A'])
        e[(m, 'eA')] = np.linalg.norm(Am - Aex) / np.linalg.norm(Aex)
        e[(m, 'eA05')] = np.linalg.norm((Am - Aex)[:, LO]) / np.linalg.norm(Aex[:, LO])
        e[(m, 'lam')] = np.median(acc[m]['lam'])
        e[(m, 'lams')] = np.median(acc[m]['lams'])
        e[(m, 'hit')] = np.mean(acc[m]['hit']) if acc[m]['hit'] else np.nan
        e[(m, 'shift')] = np.median(acc[m]['shift']) if acc[m]['shift'] else np.nan
    out.append(((x, tw), e))

L = [__doc__.splitlines()[0], '', f'eta = {ETA}t, w0 = {W0}t, strong Sigma_c pole: -Im Sigma_c > {PSTRONG}t in |w| < 1.5t', '']
for meas, lab in (('eA', 'A_c error, |w| < 2t'), ('eA05', 'A_c error, |w| < 0.5t'), ('lam', 'median |ln lam_c/lam_c^ex|'), ('lams', 'median ln lam_c/lam_c^ex (signed: > 0 too much scattering near mu)'),
                  ('hit', 'strong-pole hit fraction (0.25t, x2)'), ('shift', 'strong-pole median |shift| (t)')):
    L.append(f'--- {lab}')
    L.append(f'{"x":5s} {"twist":14s} nk  ns ' + ' '.join(f'{NAME[m]:>9s}' for m in MODELS))
    for (x, tw), e in out:
        L.append(f'{x:5s} {tw:14s} {e["nk"]:2d} {e["nstrong"]:3d} ' + ' '.join(f'{e[(m, meas)]:9.3f}' for m in MODELS))
    A = np.array([[e[(m, meas)] for m in MODELS] for _, e in out])
    L.append(f'{"median":27s}' + ' '.join(f'{v:9.3f}' for v in np.nanmedian(A, 0)))
    L.append(f'{"pooled mean" if meas == "hit" else "max":27s}'
             + ' '.join(f'{v:9.3f}' for v in (np.nanmean(A, 0) if meas == 'hit' else np.nanmax(A, 0))))
    L.append('')
# head-to-head counts: bubble (const, door) vs featureless (mom, gau) at levels 1 and 2
L.append('--- clusters where the best bubble beats the best featureless terminator (eA, eA05, lam: lower; hit: higher)')
for n in (1, 2):
    for meas in ('eA', 'eA05', 'lam', 'hit', 'shift'):
        sgn = -1 if meas == 'hit' else 1
        cnt = 0; tot = 0
        for _, e in out:
            bb = min(sgn * e[((n, 'const'), meas)], sgn * e[((n, 'door'), meas)])
            ff = min(sgn * e[((n, 'mom'), meas)], sgn * e[((n, 'gau'), meas)])
            if np.isfinite(bb) and np.isfinite(ff):
                tot += 1; cnt += bb < ff
        L.append(f'  level {n} {meas:5s}: {cnt}/{tot}')
txt = '\n'.join(L)
print(txt)
open(os.path.join(sf_util.OUT, 'realaxis_terminators.txt'), 'w').write(txt + '\n')
