"""Check the composition identity (Eq. 6 of the paper) on every converged pole of the Hubbard runs.

In the Hubbard model U u_d = (omega - eps_k) u_c at each pole, with omega the signed excitation energy without mu (E_n - E_0 for
addition, E_0 - E_n for removal) and eps_k the bare band (twist and t' included). Hence, with Sigma = omega - eps_k,
  rho = u_d/u_e = Sigma/(U - Sigma),     Z_q/Z_c = (1 - 2 Sigma/U)^2,     Z_d/Z_c = (Sigma/U)^2.
Poles are matched across the separately run c, q, e, d seeds within TOL = 1e-4 (unconverged Ritz values differ by more and are
skipped); degenerate levels are summed. rho is reconstructed as sgn(Z_c - Z_q) sqrt(Z_d/Z_e).
'Fermi-level poles': the matched pole nearest mu for each run, side, k and seed (cos/sin/exp); 'converged': its energy
agrees between the c and e Lanczos runs to 1e-5. Deviations grow with
distance from mu, where the 200-step Lanczos Ritz values are less converged; the identity itself is exact.
Output: results/composition_check.txt
  python python/check_composition.py [files ...]   (default: results/ed2d_scan, ed2d18, ed2d_nbscan; Hubbard runs storing c q e d)
"""
import glob
import sys

import numpy as np

TOL = 1e-4


def level(P, W, E):
    return W[np.abs(P - E) < TOL].sum(), np.any(np.abs(P - E) < TOL)


def main():
    files = sys.argv[1:] or sorted(glob.glob('results/ed2d_scan/*.npz') + glob.glob('results/ed2d18/*.npz')
                                   + glob.glob('results/ed2d_nbscan/*.npz'))
    seen, out = set(), []
    for fn in files:
        nm = fn.split('/')[-1]
        if nm in seen or 'tAB1_tBB1' not in nm:
            continue
        seen.add(nm)
        r = np.load(fn)
        if not all(any(k.startswith('P_') and k.split('_')[3] == o for k in r.files) for o in 'cqed'):
            continue
        E0, mu, U = float(r['E0']), float(r['mu']), float(r['U'])
        for side, sgn in (('m', -1), ('p', 1)):
            for ik in r[f'ks_{side}']:
                eps = float(r['eps'][ik])
                for t in ('cos', 'sin', 'exp'):
                    key = {o: f'P_{side}_{ik}_{o}_{t}' for o in 'cqed'}
                    if not all(k in r for k in key.values()):
                        continue
                    PW = {o: (r[key[o]], r[key[o].replace('P_', 'W_', 1)]) for o in 'cqed'}
                    Pc, Wc = PW['c']
                    Elist = np.unique(np.round(Pc[Wc > 1e-3], 6))
                    Enear = Elist[np.argmin(np.abs(sgn * (Elist - E0) - mu))] if len(Elist) else None
                    for E in Elist:
                        z, ok = {}, True
                        for o in 'cqed':
                            z[o], found = level(*PW[o], E)
                            ok &= bool(found) or o in 'qd'      # q or d may vanish exactly at a pole
                        if not ok or z['e'] <= 0:
                            continue
                        spread = max(np.abs(PW[o][0][PW[o][1] > 1e-6] - E).min() for o in 'ce')   # c and e seeds agree?
                        w = sgn * (E - E0)
                        S = w - eps
                        rho = np.sign(z['c'] - z['q']) * np.sqrt(z['d'] / z['e'])
                        out.append(dict(run=nm, near=abs(sgn * (E - E0) - mu) < 1.0, fermi=bool(E == Enear), conv=bool(spread < 1e-5), Zc=z['c'],
                                        d_rho=abs(rho - S / (U - S)), d_q=abs(z['q'] / z['c'] - (1 - 2 * S / U) ** 2),
                                        d_d=abs(z['d'] / z['c'] - (S / U) ** 2)))
    lines = [__doc__.strip().splitlines()[0], f'{len(seen)} runs, {len(out)} matched poles with Z_c > 1e-3', '']
    for lab, sel in (('Fermi-level, converged', [o for o in out if o['fermi'] and o['conv']]),
                     ('Fermi-level poles', [o for o in out if o['fermi']]),
                     ('all matched poles', out), ('poles within 1t of mu', [o for o in out if o['near']]),
                     ('poles with Z_c > 0.05', [o for o in out if o['Zc'] > 0.05])):
        if not sel:
            continue
        for key, name in (('d_rho', '|rho - Sigma/(U-Sigma)|'), ('d_q', '|Z_q/Z_c - (1-2Sigma/U)^2|'), ('d_d', '|Z_d/Z_c - (Sigma/U)^2|')):
            v = np.array([o[key] for o in sel])
            lines.append(f'{lab:24s} n={len(sel):6d}  {name:30s} median {np.median(v):.1e}  95% {np.percentile(v, 95):.1e}  '
                         f'99% {np.percentile(v, 99):.1e}  max {v.max():.1e}')
        lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    with open('results/composition_check.txt', 'w') as fh:
        fh.write(txt + '\n')


if __name__ == '__main__':
    main()
