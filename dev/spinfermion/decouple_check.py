"""T4e: can the composite statics be decoupled? 10-site tilted cluster (L1 = (3,1), L2 = (-1,3)), periodic, CPU ED.

Basis {c, d, rho^e_d, sigma^e_d} (lower-band composites, all 9 offsets): rho^e_d = e_{0 up} n_d, sigma^e_d = e_{0 up} S^z_d +
e_{0 dn} S^-_d, e_{j s} = c_{j s}(1 - n_{j -s}). Statics S = <{A, B^+}>, M1 = <{[A, H], B^+}> at each k:
  exact      from ED vectors
  trunc2     operator algebra (normal ordering), each string's expectation from a two-site cumulant truncation: every one-
             and two-site correlator exact (spin and density correlations, dressed hoppings), connected correlations
             among >= 3 sites dropped. Hubbard-I / Roth-type decouplings are cruder than this.
  trunc1     one-site truncation: only on-site correlators exact (Hubbard-I level), all two-site cumulants dropped
             except the bare one-body <c^+_i c_j> (kept, else nothing propagates)
Compared: projected G_c with each statics vs the exact G_c (Lanczos); errors of the composite block S', M' (diagonal,
q-off-diagonal, rho-sigma) relative to exact.
  venv/bin/python decouple_check.py [--nup 4 --ndn 4 --tp -0.3 --U 8]"""
import argparse, itertools, os, pickle, sys, time
from functools import lru_cache
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_util  # noqa: E402
HERE = sf_util.OUT   # outputs and caches: results/spinfermion
from ladder_proj import analyze_measure  # noqa: E402
from composite_q import poles  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--nup', type=int, default=4); ap.add_argument('--ndn', type=int, default=4)
ap.add_argument('--tp', type=float, default=-0.3); ap.add_argument('--U', type=float, default=8.0)
args = ap.parse_args()

# ---------------------------------------------------------------- lattice
L1, L2 = np.array([3, 1]), np.array([-1, 3])
MT = np.array([L1, L2]).T.astype(float)


def red(p):
    f = np.linalg.solve(MT, np.asarray(p, float))
    fl = np.floor(f + 1e-9)
    return tuple(int(round(v)) for v in np.asarray(p) - MT @ fl)


keys = sorted({red((x, y)) for x in range(-8, 9) for y in range(-8, 9)})
NS = len(keys); assert NS == 10
SITE = {k: i for i, k in enumerate(keys)}
R = np.array(keys, float)
site_of = lambda p: SITE[red(p)]  # noqa: E731
NN = [(1, 0), (-1, 0), (0, 1), (0, -1)]; NNN = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
ks = []
for n1 in range(-6, 7):
    for n2 in range(-6, 7):
        k = 2 * np.pi * np.linalg.solve(np.array([L1, L2], float), [n1, n2])
        k = np.mod(k + np.pi, 2 * np.pi) - np.pi
        if not any(np.allclose(np.mod(k - q + np.pi, 2 * np.pi) - np.pi, 0, atol=1e-8) for q in ks):
            ks.append(k)
ks = np.array(ks); assert len(ks) == NS
t, tp, U = 1.0, args.tp, args.U
mode = lambda s, sg: s + NS * sg  # noqa: E731

# H as strings: (coef, ((mode, dag), ...)), dag=1 creation
HT = []
for s in range(NS):
    for dlist, amp in ((NN, -t), (NNN, -tp)):
        for dv in dlist:
            o = site_of(R[s] + dv)
            for sg in (0, 1):
                HT.append((amp, ((mode(o, sg), 1), (mode(s, sg), 0))))
    HT.append((U, ((mode(s, 0), 1), (mode(s, 0), 0), (mode(s, 1), 1), (mode(s, 1), 0))))


# ---------------------------------------------------------------- sparse Fock states (full integer index)
def apply_op(st, m, dag):
    idx, val = st
    bit = np.int64(1) << m
    has = (idx & bit) != 0
    sel = ~has if dag else has
    i2 = idx[sel]
    sign = 1 - 2 * (np.bitwise_count(i2 & (bit - 1)).astype(np.int64) & 1)
    return i2 ^ bit, val[sel] * sign


def apply_string(ops, st):
    for m, dag in reversed(ops):
        st = apply_op(st, m, dag)
        if len(st[0]) == 0:
            break
    return st


def inner(a, b):
    ia, va = a; ib, vb = b
    _, x, y = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
    return np.vdot(va[x], vb[y])


def sector(nu, nd):
    ups = [sum(1 << i for i in c) for c in itertools.combinations(range(NS), nu)]
    dns = [sum(1 << (i + NS) for i in c) for c in itertools.combinations(range(NS), nd)]
    return np.sort(np.array([u | d for u in ups for d in dns], np.int64))


def hmat(basis):
    D = len(basis)
    rows, cols, vals = [], [], []
    src = np.arange(D)
    for amp, ops in HT:
        idx, val, sidx = basis.copy(), np.ones(D), src.copy()
        for m, dag in reversed(ops):
            bit = np.int64(1) << m
            has = (idx & bit) != 0
            sel = ~has if dag else has
            idx, val, sidx = idx[sel], val[sel], sidx[sel]
            val = val * (1 - 2 * (np.bitwise_count(idx & (bit - 1)).astype(np.int64) & 1))
            idx = idx ^ bit
        r = np.searchsorted(basis, idx)
        rows.append(r); cols.append(sidx); vals.append(amp * val)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(D, D))


def to_dense(st, basis):
    v = np.zeros(len(basis), complex)
    if len(st[0]):
        np.add.at(v, np.searchsorted(basis, st[0]), st[1])
    return v


t0 = time.time()
nu, nd = args.nup, args.ndn
B0, Bm, Bp = sector(nu, nd), sector(nu - 1, nd), sector(nu + 1, nd)
H0, Hm, Hp = hmat(B0), hmat(Bm), hmat(Bp)
e0, v0 = eigsh(H0, k=8, which='SA', tol=1e-12); o = np.argsort(e0); e0, v0 = e0[o], v0[:, o]
E0 = e0[0]
em = eigsh(Hm, k=1, which='SA')[0][0]; ep = eigsh(Hp, k=1, which='SA')[0][0]
mu = (ep - em) / 2
g = int(np.sum(e0 - E0 < 1e-8))
print(f'N={nu + nd} dims {len(B0)}/{len(Bm)}/{len(Bp)}  E0 {E0:.6f} degeneracy {g}, gap {e0[g] - E0:.3f}  mu {mu:.4f}  '
      f'({time.time() - t0:.0f}s)', flush=True)


def translate(basis, v, shift):
    """T_shift |v> on a sector (fermion sign of the mode permutation)"""
    perm = np.array([mode(site_of(R[s] + shift), sg) for sg in (0, 1) for s in range(NS)])
    newi = np.zeros(len(basis), np.int64); par = np.zeros(len(basis), np.int64)
    occ = [((basis >> m) & 1).astype(bool) for m in range(2 * NS)]
    for m in range(2 * NS):
        newi |= occ[m].astype(np.int64) << perm[m]
    for a in range(2 * NS):
        for b in range(a + 1, 2 * NS):
            if perm[a] > perm[b]:
                par ^= (occ[a] & occ[b]).astype(np.int64)
    out = np.zeros(len(basis), complex)
    out[np.searchsorted(basis, newi)] = v * (1 - 2 * par)
    return out


if g > 1:                                    # pick a momentum eigenstate inside the degenerate manifold
    V = v0[:, :g].astype(complex)
    for _ in range(20):                      # ARPACK can miss degenerate copies: close the span under translations
        W = np.hstack([V] + [np.array([translate(B0, V[:, i], sh) for i in range(V.shape[1])]).T for sh in ((1, 0), (0, 1))])
        Q, sv, _ = np.linalg.svd(W, full_matrices=False)
        Vn = Q[:, sv > 1e-8 * sv[0]]
        if Vn.shape[1] == V.shape[1]:
            break
        V = Vn
    hres = max(np.linalg.norm(H0 @ V[:, i] - E0 * V[:, i]) for i in range(V.shape[1]))
    print(f'ground manifold closed under translations: dim {V.shape[1]}, max |H v - E0 v| {hres:.1e}', flush=True)
    g = V.shape[1]
    Tx =V.conj().T @ np.array([translate(B0, V[:, i], (1, 0)) for i in range(g)]).T
    Ty = V.conj().T @ np.array([translate(B0, V[:, i], (0, 1)) for i in range(g)]).T
    w, X = np.linalg.eig(Tx + 0.7071 * Ty)
    vsel = V @ X[:, 0]; vsel /= np.linalg.norm(vsel)
    Kx = np.angle(np.vdot(vsel, translate(B0, vsel, (1, 0)))); Ky = np.angle(np.vdot(vsel, translate(B0, vsel, (0, 1))))
    chk = np.linalg.norm(translate(B0, vsel, (1, 0)) - np.exp(1j * Kx) * vsel)
    print(f'momentum eigenstate K = ({Kx / np.pi:+.3f}, {Ky / np.pi:+.3f}) pi, |T psi - e^iK psi| {chk:.1e}', flush=True)
    psi = (B0, vsel)
else:
    psi = (B0, v0[:, 0].astype(complex))


# ---------------------------------------------------------------- fields as strings
def c_(s, sg): return ((mode(s, sg), 0),)
def cd_(s, sg): return ((mode(s, sg), 1),)


def prod(*terms):
    """terms: lists of (coef, ops) -> product list"""
    out = [(1.0, ())]
    for T in terms:
        out = [(a * b, x + y) for a, x in out for b, y in T]
    return out


def e_(s, sg):
    return [(1.0, c_(s, sg)), (-1.0, c_(s, sg) + cd_(s, 1 - sg) + c_(s, 1 - sg))]


def n_(s, sg):
    return [(1.0, cd_(s, sg) + c_(s, sg))]


def field(name, j, d):
    m = site_of(R[j] + np.array(d))
    if name == 'c':
        return [(1.0, c_(j, 0))]
    if name == 'd':
        return [(1.0, c_(j, 0) + cd_(j, 1) + c_(j, 1))]
    if name == 'rhoe':
        return prod(e_(j, 0), n_(m, 0) + n_(m, 1))
    if name == 'sige':
        sz = [(0.5, n_(m, 0)[0][1]), (-0.5, n_(m, 1)[0][1])]
        sm = [(1.0, cd_(m, 1) + c_(m, 0))]
        return prod(e_(j, 0), sz) + prod(e_(j, 1), sm)
    raise KeyError(name)


OFFS = [tuple(int(v) for v in keys[i]) for i in range(NS) if keys[i] != (0, 0)]
FIELDS = [('c', (0, 0)), ('d', (0, 0))] + [('rhoe', d) for d in OFFS] + [('sige', d) for d in OFFS]
NF = len(FIELDS)


def adj(T):
    return [(np.conj(a), tuple((m, 1 - g) for m, g in reversed(ops))) for a, ops in T]


def apply_op_list(T, st):
    idx, val = [], []
    for a, ops in T:
        i, v = apply_string(ops, st)
        idx.append(i); val.append(a * v)
    idx, val = np.concatenate(idx), np.concatenate(val)
    u, inv = np.unique(idx, return_inverse=True)
    acc = np.zeros(len(u), complex); np.add.at(acc, inv, val)
    return u, acc


# ---------------------------------------------------------------- exact statics (vectors)
t0 = time.time()
Am = {}; Ap = {}
for a, (nm, d) in enumerate(FIELDS):
    for j in range(NS):
        F = field(nm, j, d)
        Am[a, j] = to_dense(apply_op_list(F, psi), Bm)          # A psi       (N-1)
        Ap[a, j] = to_dense(apply_op_list(adj(F), psi), Bp)     # A^+ psi     (N+1)
HAm = {key: Hm @ v for key, v in Am.items()}
HAp = {key: Hp @ v for key, v in Ap.items()}
S_ex = np.zeros((NS, NF, NF), complex); M_ex = np.zeros((NS, NF, NF), complex)
for r in range(NS):
    for a in range(NF):
        for b in range(NF):
            ab = np.vdot(Ap[a, 0], Ap[b, r]); ba = np.vdot(Am[b, r], Am[a, 0])
            S_ex[r, a, b] = ab + ba
            M_ex[r, a, b] = np.vdot(Ap[a, 0], HAp[b, r]) - E0 * ab + E0 * ba - np.vdot(Am[b, r], HAm[a, 0])
print(f'exact statics ({time.time() - t0:.0f}s)', flush=True)


# ---------------------------------------------------------------- operator algebra
def okey(op):  # canonical order: creators (mode asc) then annihilators (mode desc)
    m, g = op
    return (0, m) if g else (1, -m)


@lru_cache(maxsize=None)
def normal(ops):
    """normal-ordered expansion: tuple of (coef, ops)"""
    for i in range(len(ops) - 1):
        x, y = ops[i], ops[i + 1]
        if okey(x) > okey(y) or x == y:
            if x == y:
                return ()
            out = {}
            sw = ops[:i] + (y, x) + ops[i + 2:]
            for c, s in normal(sw):
                out[s] = out.get(s, 0) - c
            if x[0] == y[0] and x[1] == 0 and y[1] == 1:       # c c^+ = 1 - c^+ c
                for c, s in normal(ops[:i] + ops[i + 2:]):
                    out[s] = out.get(s, 0) + c
            return tuple((c, s) for s, c in out.items() if c != 0)
    return ((1, ops),)


def no_list(T):
    out = {}
    for a, ops in T:
        for c, s in normal(tuple(ops)):
            out[s] = out.get(s, 0) + a * c
    return {s: c for s, c in out.items() if abs(c) > 1e-14}


def sites_of(T):
    return {m % NS for _, ops in T for m, _ in ops}


def comm_H(A):
    sa = sites_of(A)
    hs = [(h, o) for h, o in HT if {m % NS for m, _ in o} & sa]
    T = [(a * h, x + o) for a, x in A for h, o in hs] + [(-a * h, o + x) for a, x in A for h, o in hs]
    return list(no_list(T).items())


def anti(X, Bd):
    XL = list(X.items())
    T = [(a * b, x + y) for x, a in XL for b, y in Bd] + [(a * b, y + x) for x, a in XL for b, y in Bd]
    return no_list(T)


# exact single-string expectation (validation)
@lru_cache(maxsize=None)
def ex_str(ops):
    return inner(psi, apply_string(ops, psi))


# truncated expectation
@lru_cache(maxsize=None)
def piece_ev(pa):
    return ex_str(pa)


@lru_cache(maxsize=None)
def pair_ev(pa, pb):
    return ex_str(pa + pb)


@lru_cache(maxsize=None)
def partitions(n):
    if n == 0:
        return [[]]
    def rec(items):
        if not items:
            yield []
            return
        f, rest = items[0], items[1:]
        for r in rec(rest):
            yield [(f,)] + r
        for i in range(len(rest)):
            for r in rec(rest[:i] + rest[i + 1:]):
                yield [(f, rest[i])] + r
    return list(rec(list(range(n))))


def perm_sign(order, odd):
    seq = [p for p in order if odd[p]]
    inv = sum(1 for i in range(len(seq)) for j in range(i + 1, len(seq)) if seq[i] > seq[j])
    return -1 if inv & 1 else 1


@lru_cache(maxsize=None)
def trunc(ops, level):
    st = [m % NS for m, _ in ops]
    order = sorted(range(len(ops)), key=lambda i: (st[i], i))
    inv = sum(1 for i in range(len(order)) for j in range(i + 1, len(order)) if order[i] > order[j])
    sgn = -1 if inv & 1 else 1
    sites = sorted(set(st))
    pieces = [tuple(ops[i] for i in order if st[i] == s) for s in sites]
    n = len(pieces)
    odd = [len(p) & 1 for p in pieces]
    if level == 2 and n <= 2:
        return ex_str(ops)
    if n == 1:
        return ex_str(ops)
    tot = 0
    for part in partitions(n):
        val = 1.0 + 0j
        for blk in part:
            if len(blk) == 1:
                if odd[blk[0]]:
                    val = 0; break
                val *= piece_ev(pieces[blk[0]])
            else:
                a, b = blk
                if odd[a] != odd[b]:
                    val = 0; break
                if level == 1:
                    # Hubbard-I level: keep only bare one-body two-site cumulants c^+_i c_j
                    if not (len(pieces[a]) == 1 and len(pieces[b]) == 1):
                        val = 0; break
                    val *= pair_ev(pieces[a], pieces[b])
                else:
                    c2 = pair_ev(pieces[a], pieces[b]) - (0 if odd[a] else piece_ev(pieces[a]) * piece_ev(pieces[b]))
                    val *= c2
            if val == 0:
                break
        if val != 0:
            order2 = [p for blk in part for p in blk]
            tot += val * perm_sign(order2, odd)
    return sgn * tot


t0 = time.time()
S_tr = {1: np.zeros((NS, NF, NF), complex), 2: np.zeros((NS, NF, NF), complex)}
M_tr = {1: np.zeros((NS, NF, NF), complex), 2: np.zeros((NS, NF, NF), complex)}
val_err = []
for a, (nm, d) in enumerate(FIELDS):
    A = field(nm, 0, d)
    CA = comm_H(A)
    for r in range(NS):
        for b, (nb, db) in enumerate(FIELDS):
            Bd = adj(field(nb, r, db))
            for lab, X, store in (('S', A, S_tr), ('M', CA, M_tr)):
                XL = dict((tuple(o), c) for c, o in X) if lab == 'S' else dict(X)
                ac = anti(XL, Bd)
                for lev in (1, 2):
                    store[lev][r, a, b] = sum(c * trunc(s, lev) for s, c in ac.items())
                if a < 3 and b < 3 and r < 3:                       # validate the algebra against the vectors
                    exv = sum(c * ex_str(s) for s, c in ac.items())
                    ref = (S_ex if lab == 'S' else M_ex)[r, a, b]
                    val_err.append(abs(exv - ref))
    print(f'field {a + 1}/{NF} ({time.time() - t0:.0f}s, strings cached {trunc.cache_info().currsize})', flush=True)
print(f'algebra vs vectors: max |diff| {max(val_err):.2e} over {len(val_err)} checks', flush=True)


# ---------------------------------------------------------------- k space, projections, exact G
def tok(Sr, k):
    return np.einsum('r,rab->ab', np.exp(1j * R @ k), Sr)


def lanczos(v, Hs, n=200):
    nrm = np.linalg.norm(v)
    if nrm < 1e-12:
        return np.array([]), np.array([])
    q = v / nrm; qp = np.zeros_like(q); b = 0; al, be = [], []
    for _ in range(min(n, Hs.shape[0])):
        w = Hs @ q - b * qp
        a = np.vdot(q, w).real; w -= a * q
        al.append(a); b = np.linalg.norm(w); be.append(b)
        if b < 1e-10:
            break
        qp, q = q, w / b
    from scipy.linalg import eigh_tridiagonal
    e, V = eigh_tridiagonal(np.array(al), np.array(be[:-1]))
    return e, nrm ** 2 * V[0] ** 2


err = lambda G, Ge: np.linalg.norm(G - Ge) / np.linalg.norm(Ge)  # noqa: E731
res = []
for ik, k in enumerate(ks):
    ph = np.exp(-1j * R @ k) / np.sqrt(NS)
    vm = sum(ph[j] * to_dense(apply_string(c_(j, 0), psi), Bm) for j in range(NS))
    vp = sum(np.conj(ph[j]) * to_dense(apply_string(cd_(j, 0), psi), Bp) for j in range(NS))
    er, wr = lanczos(vm, Hm); ea, wa = lanczos(vp, Hp)
    s = np.concatenate([E0 - er, ea - E0]) - mu; w = np.concatenate([wr, wa])
    ex = analyze_measure(s, w)
    row = dict(k=k, ex=ex, eps=-2 * (np.cos(k[0]) + np.cos(k[1])) - 4 * tp * np.cos(k[0]) * np.cos(k[1]))
    Sk = {'exact': tok(S_ex, k)}; Mk = {'exact': tok(M_ex, k)}
    for lev in (1, 2):
        Sk[f'trunc{lev}'] = tok(S_tr[lev], k); Mk[f'trunc{lev}'] = tok(M_tr[lev], k)
    for nm in Sk:
        Sm, Mm = Sk[nm], (Mk[nm] + Mk[nm].conj().T) / 2 - mu * Sk[nm]
        Sm = (Sm + Sm.conj().T) / 2
        row[nm] = analyze_measure(*poles(Sm, Mm, 0))
        row[nm + '_SM'] = (Sm, Mm)
    res.append(row)

pickle.dump(dict(res=res, S_ex=S_ex, M_ex=M_ex, S_tr=S_tr, M_tr=M_tr, mu=mu, E0=E0, ks=ks, FIELDS=FIELDS),
            open(os.path.join(HERE, f'decouple_check_n{nu}_{nd}.pkl'), 'wb'))


def blockerr(A, B, mask):
    return np.linalg.norm((A - B)[mask]) / max(np.linalg.norm(B[mask]), 1e-14)


L = [f'10-site tilted, N = {nu + nd} (x = {1 - (nu + nd) / NS:.2f}), U = {U}, tp = {tp}; mu = {mu:.3f}', '',
     'k (pi)            eps  | G_c err: trunc1 trunc2 | W15 ex/t1/t2 | lam_qt ex/t1/t2 | block err (S'', M'') t2: diag, q-off, rho-sig']
nr = 9
for row in res:
    k = row['k'] / np.pi
    Se, Me = row['exact_SM']; S2, M2 = row['trunc2_SM']
    i = np.arange(NF); comp = i >= 2
    rho = (i >= 2) & (i < 2 + nr); sig = i >= 2 + nr
    dmask = np.zeros((NF, NF), bool); dmask[comp, comp] = True
    dg = np.eye(NF, dtype=bool) & dmask
    rs = np.outer(rho, sig) | np.outer(sig, rho)
    off = dmask & ~dg & ~rs
    s = (f'({k[0]:+.2f},{k[1]:+.2f}) {row["eps"]:+5.2f} | {err(row["trunc1"]["Gc"], row["ex"]["Gc"]) if row["trunc1"] else np.nan:5.2f}'
         f' {err(row["trunc2"]["Gc"], row["ex"]["Gc"]) if row["trunc2"] else np.nan:5.2f} |'
         f' {row["ex"]["W15"]:.2f}/{row["trunc1"]["W15"] if row["trunc1"] else np.nan:.2f}/{row["trunc2"]["W15"] if row["trunc2"] else np.nan:.2f} |'
         f' {row["ex"]["lamq"]:5.1f}/{row["trunc1"]["lamq"] if row["trunc1"] else np.nan:5.1f}/{row["trunc2"]["lamq"] if row["trunc2"] else np.nan:5.1f} |'
         f' S {blockerr(S2, Se, dg):.2f} {blockerr(S2, Se, off):.2f} {blockerr(S2, Se, rs):.2f}'
         f'  M {blockerr(M2, Me, dg):.2f} {blockerr(M2, Me, off):.2f} {blockerr(M2, Me, rs):.2f}'
         f' | exact-proj G err {err(row["exact"]["Gc"], row["ex"]["Gc"]):.2f}')
    L.append(s)
txt = '\n'.join(L)
print(txt)
open(os.path.join(HERE, f'decouple_check_n{nu}_{nd}.txt'), 'w').write(txt + '\n')
