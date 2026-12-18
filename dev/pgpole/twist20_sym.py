"""Inputs of the twist test (phi_twist.py; pgpole_notes.tex, Sec. "Twist test") on a momentum-sector cluster (ed2d_sym):
per twist, G_c at every k (ed2d_sym run, kinds c, removal and addition at all k) and, from the same ground state, the
transverse spin spectrum (1/N) <0| S^-_p (z - H)^-1 S^+_p |0>, S^+_p = sum_j e^{i p.r_j} c^dag_{j,up} c_{j,dn}, at every
periodic momentum p (the 'Sp' key of ed2d.spin_charge). For N_up = N_dn the global spin flip maps S^+ onto S^-, so Sp alone
gives the spin levels at every p. Also stores the Sz = 1 ground energy at the ground momentum (multiplet check).

  python dev/pgpole/twist20_sym.py run --L1 4 2 --L2 -2 4 --twist tx ty --tp -0.3 --U 8 --nup 7 --out DIR
     -> DIR/ed2d_sym_tw20/<name>.npz (G_c, ed2d.run layout) and DIR/ed2d_spinq_tw20/<name>.npz (E0, pgrid, BP/BW_Sp_ip_exp)
  python dev/pgpole/twist20_sym.py check DIR/ed2d_spinq_tw20/X.npz REF.npz   # Sp levels/weights vs an ed2d.run --spinq file
GPU only (the compiled ed2d_sym module); run outside the Claude Code sandbox.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_up = os.path.dirname(os.path.dirname(HERE))                         # repo checkout, or the remote tree (dev/ + hidden-fermion-ed/)
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
import ed2d  # noqa: E402
sys.path.insert(0, os.environ.get('ED2D_GPU_DIR', os.path.join(REPO, 'cuda_ed')))
import ed2d_sym  # noqa: E402  (the compiled module, cached before python/ed2d_sym.py puts python/ first on sys.path)
assert hasattr(ed2d_sym, 'apply_mono'), f'{ed2d_sym.__file__} is not the compiled module (or predates apply_mono)'
_spec = importlib.util.spec_from_file_location('ed2d_sym_driver', os.path.join(REPO, 'python', 'ed2d_sym.py'))
sd = importlib.util.module_from_spec(_spec)                          # python/ed2d_sym.py (the .so has the same name)
_spec.loader.exec_module(sd)

CD, C = 1, 0
SP = [CD | 0 << 2, C | 1 << 2]                                       # c^dag_{j,up} c_{j,dn} (role 0 = site j)


def spinq(model, U, nup, ndn, gsK, m=200, log=print):
    """Sp spectrum at every periodic p, averaged with equal weights over the degenerate ground momenta gsK."""
    S = model.load()
    cl, N = model.cl, model.N
    ps = ed2d.pgrid(cl)
    t0 = time.time()
    out = dict(pgrid=ps, gs_K=np.array(gsK))
    acc, Esz1 = {}, []
    for iK in gsK:
        E, psi, info = sd.lanczos_gs(model.sector(nup, ndn, iK), U)
        out['E0'] = E
        src = model.sector(nup, ndn, iK)
        for ip, p in enumerate(ps):
            coef = np.exp(1j * cl.sites @ p) / np.sqrt(N)
            q = model.target(iK, coef)
            tgt = model.sector(nup + 1, ndn - 1, q)
            y = S.DVec(2 * tgt.dim)
            y.zero()
            S.apply_mono(src, tgt, psi, y, np.ascontiguousarray(coef, dtype=complex), SP, None)
            P, W = sd.cfrac(tgt, y, U, m)
            del y
            acc.setdefault(ip, []).append((P, W / len(gsK)))
            if ip == 0:
                Esz1.append(float(sd.lanczos_E(tgt, U, nev=1)[0][0]))
                log(f'  K index {iK}: Sz = 1 ground at the same K {Esz1[-1]:.10f} (E0 {E:.10f}, diff {Esz1[-1] - E:+.2e})')
            model._secs.pop((nup + 1, ndn - 1, q), None)
            log(f'  K index {iK}: Sp p={np.round(p / np.pi, 3)}pi weight {W.sum():.4f} lowest {P.min() - E:+.4f} '
                f'({time.time() - t0:.1f}s)')
        del psi
        model.drop_sectors()
    for ip, lst in acc.items():
        out[f'BP_Sp_{ip}_exp'] = np.concatenate([p for p, _ in lst])
        out[f'BW_Sp_{ip}_exp'] = np.concatenate([w for _, w in lst])
    out['E_sz1'] = np.array(Esz1)
    return out


def run_cli(a):
    assert a.nup == a.ndn, 'the spin part assumes N_up = N_dn'
    cl = sd.make_cluster(a)
    model = sd.SymModel(cl)
    ks = list(range(cl.N))
    name = f'{cl.name()}_tAA1_tAB1_tBB1_U{a.U:g}_n{a.nup}.npz'
    print(f'{cl.name()} N={cl.N} ({a.nup},{a.ndn}) U={a.U} kappa={np.round(model.kappa / np.pi, 4)}pi', flush=True)
    dg, ds = os.path.join(a.out, 'ed2d_sym_tw20'), os.path.join(a.out, 'ed2d_spinq_tw20')
    os.makedirs(dg, exist_ok=True)
    os.makedirs(ds, exist_ok=True)
    fg = os.path.join(dg, name)
    if os.path.exists(fg) and not a.redo:
        r = dict(np.load(fg, allow_pickle=True))
        print(f'  G_c from {fg}', flush=True)
    else:
        r = sd.run(model, a.U, a.nup, a.ndn, kinds=('c',), m=a.m, ks_m=ks, ks_p=ks, log=lambda s: print(s, flush=True))
        np.savez_compressed(fg, **r)
        print(f'  saved {fg}', flush=True)
    gsK = [int(i) for i in np.atleast_1d(r['gs_K'])]
    s = spinq(model, a.U, a.nup, a.ndn, gsK, m=a.m, log=lambda t: print(t, flush=True))
    s.update(N=cl.N, ks=cl.ks, theta=cl.theta, tp=cl.tp, U=a.U, nup=a.nup, ndn=a.ndn, mu=r['mu'], E0_c=r['E0'])
    fs = os.path.join(ds, name)
    np.savez_compressed(fs, **s)
    print(f'  saved {fs}', flush=True)


def check(a):
    """Sp levels and weights of a twist20_sym file against an ed2d.run --spinq reference (same cluster and twist)."""
    s, r = np.load(a.sym), np.load(a.ref)
    assert np.allclose(s['pgrid'], r['pgrid'])
    worst = 0.0
    for ip in range(len(s['pgrid'])):
        Ps, Ws = s[f'BP_Sp_{ip}_exp'], s[f'BW_Sp_{ip}_exp']
        Pr, Wr = r[f'BP_Sp_{ip}_exp'], r[f'BW_Sp_{ip}_exp']
        m0 = [abs(Ws.sum() - Wr.sum()), abs((Ws * Ps).sum() - (Wr * Pr).sum()), abs((Ws * Ps ** 2).sum() - (Wr * Pr ** 2).sum())]
        lo = lambda P, W: P[W > 1e-3 * W.sum()].min() if W.sum() > 1e-12 else np.nan
        dl = abs(lo(Ps, Ws) - lo(Pr, Wr)) if Ws.sum() > 1e-12 else 0.0
        worst = max(worst, *m0, dl)
        print(f'  p={np.round(s["pgrid"][ip] / np.pi, 3)} M0 {Ws.sum():.6f}/{Wr.sum():.6f} lowest {dl:.1e} moments {max(m0):.1e}')
    print(f'E0 {float(s["E0"]):.10f} ref {float(r["E0"]):.10f}; worst {worst:.1e}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('run')
    q.add_argument('--L1', type=int, nargs=2, default=(4, 2))
    q.add_argument('--L2', type=int, nargs=2, default=(-2, 4))
    q.add_argument('--bc', type=int, nargs=2, default=(1, 1))
    q.add_argument('--twist', type=float, nargs=2, default=None, help='units of pi')
    q.add_argument('--tp', type=float, default=-0.3)
    q.add_argument('--U', type=float, default=8.0)
    q.add_argument('--nup', type=int, default=7)
    q.add_argument('--ndn', type=int, default=None)
    q.add_argument('--m', type=int, default=200)
    q.add_argument('--redo', action='store_true', help='recompute G_c even if its file exists')
    q.add_argument('--out', required=True)
    c = sub.add_parser('check')
    c.add_argument('sym')
    c.add_argument('ref')
    a = p.parse_args()
    if a.cmd == 'run':
        a.ndn = a.nup if a.ndn is None else a.ndn
        run_cli(a)
    else:
        check(a)


if __name__ == '__main__':
    main()
