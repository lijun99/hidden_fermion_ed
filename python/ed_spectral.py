"""Finite-temperature ED spectral functions of the c/q chain.

    H = -sum_<ij>,s [ tc (c^dag_is c_js + h.c.) + tq (q^dag_is q_js + h.c.) ]
        + U sum_i n_iup n_idn - mu N,      q_is = c_is (2 n_i,sbar - 1)

on an L-site ring (PBC). Parametrize tc = t(1 + delta), tq = t(1 - delta):
delta = +1 is free electrons, delta = -1 the free q-gas (Gleis-Kotliar),
delta = 0 the self-dual Arrachea-Aligia point (t_AA = t_BB = 2t, t_AB = 2t delta).

Grand-canonical Lehmann sum over all (N_up, N_dn) sectors, spin up only:
    A_O(k,w) = (1/Z) sum_{n,m} |<m|O^dag_k|n>|^2 (e^{-b K_n} + e^{-b K_m}) delta(w - K_m + K_n)
for O = c, q, with K = E - mu N. Pairs where both Boltzmann weights are below
WCUT are dropped. Output is a histogram on a fine w grid; the removal part
(weight e^{-b K_m}) is stored separately so that n_O(k) = int A^-_O(k,w) dw.
"""
import argparse
import time
from math import comb

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh

WCUT = 1e-10
WMAX, DW = 20.0, 0.002


def sector_states(L, a, b):
    """Sorted bit strings with a up (even bits 2i) and b down (odd bits 2i+1) electrons."""
    ups = [sum(1 << (2 * i) for i in c) for c in __import__('itertools').combinations(range(L), a)]
    dns = [sum(1 << (2 * i + 1) for i in c) for c in __import__('itertools').combinations(range(L), b)]
    return np.sort(np.add.outer(np.array(ups, np.int64), np.array(dns, np.int64)).ravel())


def bit(S, m):
    return (S >> m) & 1


def popcount(x):
    if hasattr(np, 'bitwise_count'):
        return np.bitwise_count(x).astype(np.int64)
    x = np.asarray(x, dtype=np.uint64)                  # numpy < 2
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(axis=-1).astype(np.int64)


def hop_ops(L, S, bc=1, with_x=False):
    """Sparse T_c = sum c^dag c + h.c. and T_q = sum q^dag q + h.c. within one sector.

    bc multiplies the wrap-around bond (L-1, 0): +1 periodic, -1 antiperiodic.
    with_x also returns the bond-charge operator T_x = sum c^dag_is c_js (n_i,sbar + n_j,sbar) + h.c.
    """
    rows, cols, vc, vq, vx = [], [], [], [], []
    bonds = [(i, (i + 1) % L) for i in range(L)] if L > 2 else [(0, 1)]
    for i, j in bonds:
        w = bc if j < i else 1
        for s in range(2):
            for a, b in ((i, j), (j, i)):            # c^dag_a c_b
                ma, mb = 2 * a + s, 2 * b + s
                ok = (bit(S, mb) == 1) & (bit(S, ma) == 0)
                src = S[ok]
                lo, hi = min(ma, mb), max(ma, mb)
                between = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                sgn = w * (1 - 2 * (popcount(src & between) & 1))
                new = src ^ (1 << ma) ^ (1 << mb)
                na, nb = bit(src, 2 * a + 1 - s), bit(src, 2 * b + 1 - s)
                f = (2 * na - 1) * (2 * nb - 1)
                rows.append(np.searchsorted(S, new))
                cols.append(np.nonzero(ok)[0])
                vc.append(sgn)
                vq.append(sgn * f)
                vx.append(sgn * (na + nb))
    n = len(S)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    Tc = coo_matrix((np.concatenate(vc).astype(float), (rows, cols)), shape=(n, n)).tocsr()
    Tq = coo_matrix((np.concatenate(vq).astype(float), (rows, cols)), shape=(n, n)).tocsr()
    if with_x:
        return Tc, Tq, coo_matrix((np.concatenate(vx).astype(float), (rows, cols)), shape=(n, n)).tocsr()
    return Tc, Tq


def create_ops(L, S, S2):
    """c^dag_{j,up} and q^dag_{j,up} = (2n_{j,dn}-1) c^dag_{j,up} from sector S to S2, per site j."""
    C, Q = [], []
    for j in range(L):
        m = 2 * j
        ok = bit(S, m) == 0
        src = S[ok]
        sgn = 1 - 2 * (popcount(src & ((1 << m) - 1)) & 1)
        rows = np.searchsorted(S2, src | (1 << m))
        cols = np.nonzero(ok)[0]
        f = 2 * bit(src, m + 1) - 1
        C.append(csr_matrix((sgn.astype(float), (rows, cols)), shape=(len(S2), len(S))))
        Q.append(csr_matrix((sgn * f.astype(float), (rows, cols)), shape=(len(S2), len(S))))
    return C, Q


def run(L, delta, U, T, t=1.0, mu=None, log=print):
    tc, tq = t * (1 + delta), t * (1 - delta)
    mu = U / 2 if mu is None else mu                      # particle-hole symmetric point
    beta = 1.0 / T
    ks = 2 * np.pi * np.arange(L) / L
    phase = np.exp(1j * np.outer(ks, np.arange(L))) / np.sqrt(L)   # c^dag_k = sum_j e^{ikj} c^dag_j / sqrt(L)
    grid = np.arange(-WMAX, WMAX + DW / 2, DW)
    nb = len(grid)

    sectors = {(a, b): sector_states(L, a, b) for a in range(L + 1) for b in range(L + 1)}

    def hamiltonian(key):
        S = sectors[key]
        Tc, Tq = hop_ops(L, S)
        dbl = popcount(S & (S >> 1) & int('01' * L, 2)).astype(float)
        H = -(tc * Tc + tq * Tq)
        H = H + csr_matrix((U * dbl - mu * sum(key), (np.arange(len(S)),) * 2), shape=H.shape)
        return H

    # pass 1: grand-canonical ground-state energy (Lanczos for large sectors)
    t0 = time.time()
    K0 = np.inf
    for key, S in sectors.items():
        H = hamiltonian(key)
        e = (np.linalg.eigvalsh(H.toarray())[0] if len(S) < 400
             else eigsh(H, k=1, which='SA', return_eigenvectors=False, tol=1e-12)[0])
        K0 = min(K0, e)
    log(f'  K0={K0:.6f}  ({time.time() - t0:.1f}s)')

    eig_cache = {}

    def eig(key):
        if key not in eig_cache:
            eig_cache.clear() if len(eig_cache) > 1 else None
            E, V = np.linalg.eigh(hamiltonian(key).toarray())
            eig_cache[key] = (E, V, np.exp(-beta * (E - K0)))
        return eig_cache[key]

    Aplus = {o: np.zeros((L, nb)) for o in 'cq'}      # addition part (weight of initial state n)
    Aminus = {o: np.zeros((L, nb)) for o in 'cq'}     # removal part (weight of final state m)
    Z, lost = 0.0, 0.0
    for b in range(L + 1):
        eig_cache.clear()
        for a in range(L + 1):
            E, V, w = eig((a, b))
            Z += w.sum()
            if a == L:
                continue
            E2, V2, w2 = eig((a + 1, b))
            sel, sel2 = w > WCUT, w2 > WCUT
            if not (sel.any() or sel2.any()):
                continue
            Cj, Qj = create_ops(L, sectors[(a, b)], sectors[(a + 1, b)])
            for o, ops in (('c', Cj), ('q', Qj)):
                for ik in range(L):
                    Ok = sum(phase[ik, j] * ops[j] for j in range(L))
                    # (i) n selected, all m
                    if sel.any():
                        M = V2.T @ (Ok @ V[:, sel])                     # (dim2, nsel)
                        om = E2[:, None] - E[sel][None, :]
                        P = np.abs(M) ** 2
                        lost += _hist(Aplus[o][ik], om, P * w[sel][None, :], grid)
                        lost += _hist(Aminus[o][ik], om, P * w2[:, None], grid)
                    # (ii) m selected, n not selected
                    nsel = ~sel
                    if sel2.any() and nsel.any():
                        M = (Ok.conj().T @ V2[:, sel2]).conj().T @ V[:, nsel]   # (nsel2, n_nsel)
                        om = E2[sel2][:, None] - E[nsel][None, :]
                        P = np.abs(M) ** 2
                        lost += _hist(Aminus[o][ik], om, P * w2[sel2][:, None], grid)
                        lost += _hist(Aplus[o][ik], om, P * w[nsel][None, :], grid)
        log(f'  b={b} done ({time.time() - t0:.1f}s)')
    for o in 'cq':
        Aplus[o] /= Z * DW
        Aminus[o] /= Z * DW
    return dict(L=L, delta=delta, U=U, T=T, t=t, tc=tc, tq=tq, mu=mu, ks=ks, grid=grid,
                Ac_plus=Aplus['c'], Ac_minus=Aminus['c'], Aq_plus=Aplus['q'], Aq_minus=Aminus['q'],
                Z=Z, K0=K0, lost=lost / Z)


def _hist(row, om, W, grid):
    """Bin weights W at energies om onto row; return weight outside the grid."""
    i = np.rint((om.ravel() - grid[0]) / DW).astype(np.int64)
    Wf = W.ravel()
    inside = (i >= 0) & (i < len(grid))
    row += np.bincount(i[inside], weights=Wf[inside], minlength=len(grid))
    return Wf[~inside].sum()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--L', type=int, default=8)
    p.add_argument('--U', type=float, default=0.0)
    p.add_argument('--T', type=float, default=0.02)
    p.add_argument('--deltas', type=float, nargs='+', default=[0.0])
    p.add_argument('--out', default='results')
    args = p.parse_args()
    import os
    os.makedirs(args.out, exist_ok=True)
    for d in args.deltas:
        print(f'L={args.L} U={args.U} T={args.T} delta={d}', flush=True)
        r = run(args.L, d, args.U, args.T, log=lambda s: print(s, flush=True))
        fn = os.path.join(args.out, f'spec_L{args.L}_U{args.U:g}_T{args.T:g}_d{d:+.3f}.npz')
        np.savez_compressed(fn, **r)
        print(f'  saved {fn}; lost weight {r["lost"]:.2e}', flush=True)
