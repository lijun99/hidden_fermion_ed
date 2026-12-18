"""Step C of notes/spread_poles_plan.md: is the "else" of the Sigma_c poles one-pair content at long range, or does it need
two particle-hole pairs (a hole dragging a spin string, or the product of two dressed particles)?

Pole operators Psi_j, chains and Gram matrices as in dev/pole_fields.py (run_k reused unchanged), in momentum sectors
(dev/fields_sym.py, ed2d_sym). Field families (spin-up removal, Bloch phase phi_j = e^{-ik.r_j}/sqrt(N) at the site j of
the up annihilator; a = j + d1, b = j + d2 over every offset):

  W   c, d and the three-fermion two-site composites nu, nd, sf, pr of pole_fields.py (62 fields on 16 sites)
  P1  the complete one-pair space: every three-fermion operator c^dag_{a s} c_{b s} c_{j up}, s = up, dn, all (d1, d2)
      (contains W, K_3 = [H_0, W] and every one-pair composite on three sites)
  W5  the five/seven-fermion two-site composites of closure_fields.py (dnu, dnd, cdb, ddb, dsf, dpr): two pairs, two sites
  P2  two-pair three-site "strings" c_j X_a Y_b, (a, b) both nearest neighbors of j, or a a nearest neighbor of j and b
      one of a (b != j): n_a n_b c_{j up} (4 spin choices), S^+_a S^-_b c_{j up}, S^-_a S^+_b c_{j up},
      S^-_a n_b c_{j dn}, n_a S^-_b c_{j dn} (2 each); 10 per ordered pair, 24 pairs
  P3  electron dressed by a projected nearest-neighbor hop, the doublon-holon exciton of Imada and Suzuki [JPSJ 88,
      024701 (2019), Eq. (24): b^dag_{a,b} ~ sum_s c^dag_{a s} c_{b s} n_{a,-s} (1 - n_{b,-s})] and its Sec. 4 process
      (dark fermion from an electron absorbing a Frenkel exciton): c^dag_{a s} c_{b s} c_{j up} times n_{a,-s},
      n_{b,-s} or n_{a,-s} n_{b,-s}, with (a, b) nearest neighbors, j not in {a, b}, and a or b a nearest neighbor of j;
      3 per spin s and ordered pair, 24 pairs. With P1 they span all four projector patterns; the exciton (doublon
      created at a) is n_a - n_a n_b, its adjoint pattern (doublon destroyed at b) n_b - n_a n_b (sets X24, X24s).
  P4  spin-polaron strings of length 3 on four sites, along non-backtracking nearest-neighbor paths j -> a1 -> a2 -> a3
      (a1..a3 distinct from j and from each other): c_{j dn} S^-_{a1} S^+_{a2} S^-_{a3} (the hole's string, alternating
      flips), and the length-2 strings of P2 dressed by the spin at the end, S^+_{a1} S^-_{a2} n_{a3 s} c_{j up} and
      S^-_{a1} S^+_{a2} n_{a3 s} c_{j up}; 5 per path, 36 paths on 4x4 (label s = 4 x structure + step a2 -> a3).
  PB  electron dressed by the exchange energy of a distant bond: the ten P2 monomials (n_a n_b c, S^+_a S^-_b c,
      S^-_a S^+_b c, S^-_a n_b c_dn, n_a S^-_b c_dn; they span c_j S_a.S_b, its triplet partner (S_a x S_b).sigma c_j and
      the density terms) on nearest-neighbor bonds (a, b) that touch neither j nor a neighbor of j (P2 holds the rest);
      10 per bond, 16 bonds on 4x4.

Three-site monomials use the third role of ed2d_sym.apply_mono (site nb2[j]; cuda_ed commit "apply_mono: third site"),
four-site ones (P4) the fourth role (nb3[j]).
Fields are stored as complex64; the Gram matrix is built in chunks of 2^19 columns (memory ~ fields x 8 bytes x dim).

Analysis (`analyze`): pole content in W, W+W5 (= the complete two-site set), P1, P1+W5, P1+W5+P2, and the content of the
electron's own chain K_n at the same rank n (from the stored G_c measure; the chain is the optimal basis for G_c, so a
field set only says something about the operator when it beats or matches the chain at equal rank).

GPU access is blocked inside the Claude Code sandbox; run outside it. ED2D_GPU_DIR must hold an ed2d_sym build with the
third role.
  python dev/else_pairs.py test
  python dev/else_pairs.py run --L1 4 0 --L2 0 4 --twist 0.3333 0.3333 --tp -0.3 --U 8 --nsig 7 [--ks ...] --out DIR
  python dev/else_pairs.py analyze FILES... [--out FILE]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fields_sym as fs  # noqa: E402  (imports pole_fields, closure_fields and the compiled ed2d_sym)
import pole_fields as pf  # noqa: E402

sd, Cluster = fs.sd, fs.Cluster
C, CD, NN = fs.C, fs.CD, fs.NN
J, M, M2, M3 = 0, 1, 2, 3
NNV = [(1, 0), (-1, 0), (0, 1), (0, -1)]
UP, DN = 0, 1
T5 = ('dnu', 'dnd', 'cdb', 'ddb', 'dsf', 'dpr')
assert hasattr(fs.ed2d_sym, 'apply_mono')


def f3(typ, role, spin):
    return typ | spin << 2 | role << 3


# ---------------------------------------------------------------- field families
def offsets_map(cl):
    """Representative offset d (as in pole_fields.offsets) of every relative site, and the site map j -> j + d."""
    offs = pf.offsets(cl)
    rep = {(0, 0): (np.zeros(2), np.arange(cl.N, dtype=np.int32))}
    for d, m, _ in offs:
        rep[tuple(d)] = (np.asarray(d, dtype=float), np.asarray(m, dtype=np.int32))
    return offs, rep


def reduce_offset(cl, rep, d):
    """Representative of the offset d (any integer vector) among the keys of rep."""
    j0 = 0
    target = cl.reduce(cl.sites[j0] + np.asarray(d))[0]
    for key, (_, m) in rep.items():
        if m[j0] == target:
            return key
    raise KeyError(d)


def spin_op(sign, d):
    """S^+_d (sign +1) or S^-_d (sign -1) as two factors."""
    return [(CD, d, UP), (C, d, DN)] if sign > 0 else [(CD, d, DN), (C, d, UP)]


def mono_spec(kind, s, d1, d2, d3=None):
    """Factor list (operator order F_1 ... F_n) with sites given as offsets (0 = j, d1, d2[, d3]) for a field of family
    P1/P2/P3/P4/PB (PB uses the P2 structures; P4 needs the third path site d3, s = 4 x structure + step)."""
    if kind == 'p4':
        st = s >> 2
        if st == 0:                                             # c_{j dn} S^-_{a1} S^+_{a2} S^-_{a3}
            return spin_op(-1, d1) + spin_op(1, d2) + spin_op(-1, d3) + [(C, (0, 0), DN)]
        sg = 1 if st in (1, 2) else -1                          # S^+-_{a1} S^-+_{a2} n_{a3 s} c_{j up}
        return spin_op(sg, d1) + spin_op(-sg, d2) + [(NN, d3, (st - 1) & 1), (C, (0, 0), UP)]
    if kind == 'p1':                                            # c^dag_{a s} c_{b s} c_{j up}
        return [(CD, d1, s), (C, d2, s), (C, (0, 0), UP)]
    if kind == 'p3':                                            # c^dag_{a s} [n_{a,-s}] c_{b s} [n_{b,-s}] c_{j up}
        sp, pat = s & 1, s >> 1                                 # pat 0: n_a, 1: n_b, 2: n_a n_b
        sb = 1 - sp
        return ([(CD, d1, sp)] + ([(NN, d1, sb)] if pat in (0, 2) else []) + [(C, d2, sp)]
                + ([(NN, d2, sb)] if pat in (1, 2) else []) + [(C, (0, 0), UP)])
    # P2: s indexes the 10 spin structures
    a, b = d1, d2
    if s < 4:
        return [(NN, a, s >> 1), (NN, b, s & 1), (C, (0, 0), UP)]
    if s == 4:
        return [(CD, a, UP), (C, a, DN), (CD, b, DN), (C, b, UP), (C, (0, 0), UP)]
    if s == 5:
        return [(CD, a, DN), (C, a, UP), (CD, b, UP), (C, b, DN), (C, (0, 0), UP)]
    if s in (6, 7):
        return [(CD, a, DN), (C, a, UP), (NN, b, s - 6), (C, (0, 0), DN)]
    return [(NN, a, s - 8), (CD, b, DN), (C, b, UP), (C, (0, 0), DN)]


def is_zero(spec):
    """Same-site, same-spin repeated annihilator (or creator) next to each other: the monomial vanishes."""
    for (t1, d1, s1), (t2, d2, s2) in zip(spec, spec[1:]):
        if t1 == t2 and t1 in (C, CD) and tuple(d1) == tuple(d2) and s1 == s2:
            return True
    return False


def field_list(cl):
    """Labels (family, spin-structure, d1, d2) of W, P1, W5, P2."""
    offs, rep = offsets_map(cl)
    ds = [tuple(d) for d, _, _ in offs]
    labs = [('c', 0, (0, 0), (0, 0)), ('d', 0, (0, 0), (0, 0))]
    labs += [(t, 0, d, (0, 0)) for d in ds for t in pf.TYPES]
    allo = [(0, 0)] + ds
    for s in (UP, DN):
        for d1 in allo:
            for d2 in allo:
                if not is_zero(mono_spec('p1', s, d1, d2)):
                    labs.append(('p1', s, d1, d2))
    labs += [(t, 0, d, (0, 0)) for d in ds for t in T5]
    nn = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    pairs = []
    for a in nn:
        for b in nn:
            if a != b:
                pairs.append((a, b))
        for e in nn:
            b = (a[0] + e[0], a[1] + e[1])
            if b != (0, 0):
                pairs.append((a, b))
    seen = set()
    for a, b in pairs:
        ra, rb = reduce_offset(cl, rep, a), reduce_offset(cl, rep, b)
        if ra == (0, 0) or rb == (0, 0) or ra == rb or (ra, rb) in seen:
            continue
        seen.add((ra, rb))
        for s in range(10):
            labs.append(('p2', s, ra, rb))
    labs += [('p3', s, ra, rb) for ra, rb in exciton_pairs(cl, rep, nn) for s in range(6)]
    labs += [('p4', 4 * st + e, a1, a2) for a1, a2, e in string_paths(cl, rep) for st in range(5)]
    labs += [('pb', s, ra, rb) for ra, rb in far_bonds(cl, rep) for s in range(10)]
    labs += [('kp', s, ra, rb) for t, s, ra, rb in list(labs) if t == 'p2' and s >= 4]
    Ks = sd.SymModel(cl).Ks
    labs += [('cm', 9 * ch + 3 * m + n, (iq, 0), (0, 0)) for iq in range(cl.N) if iq != zero_q(Ks)
             for ch in (0, 1) for m in range(3) for n in range(3)]
    return labs


def step(cl, rep, d, e):
    return reduce_offset(cl, rep, (d[0] + e[0], d[1] + e[1]))


def string_paths(cl, rep):
    """Non-backtracking nearest-neighbor paths j -> a1 -> a2 -> a3 with four distinct sites, as (a1, a2, step index
    of a2 -> a3) with reduced offsets; distinct (a1, a2, a3)."""
    out, seen = [], set()
    for e1 in NNV:
        a1 = reduce_offset(cl, rep, e1)
        for e2 in NNV:
            a2 = step(cl, rep, a1, e2)
            for i3, e3 in enumerate(NNV):
                a3 = step(cl, rep, a2, e3)
                if len({(0, 0), a1, a2, a3}) < 4 or (a1, a2, a3) in seen:
                    continue
                seen.add((a1, a2, a3))
                out.append((a1, a2, i3))
    return out


def far_bonds(cl, rep):
    """Unordered nearest-neighbor bonds (a, b) with a, b not j and not a nearest neighbor of j (PB)."""
    near = {(0, 0)} | {reduce_offset(cl, rep, e) for e in NNV}
    out, seen = [], set()
    for a in rep:
        for e in ((1, 0), (0, 1)):
            b = step(cl, rep, a, e)
            if a in near or b in near or a == b or frozenset((a, b)) in seen:
                continue
            seen.add(frozenset((a, b)))
            out.append((a, b))
    return out


def exciton_pairs(cl, rep, nn):
    """Ordered nearest-neighbor bonds (a, b) with j not in {a, b} and a or b a nearest neighbor of j (P3)."""
    out, seen = [], set()
    for e in nn:
        for f in nn:
            g = (e[0] + f[0], e[1] + f[1])
            for a, b in ((e, g), (g, e)):
                if (0, 0) in (a, b):
                    continue
                ra, rb = reduce_offset(cl, rep, a), reduce_offset(cl, rep, b)
                if ra == (0, 0) or rb == (0, 0) or ra == rb or (ra, rb) in seen:
                    continue
                seen.add((ra, rb))
                out.append((ra, rb))
    return out


def lab_str(lab):
    t, s, d1, d2 = lab
    return f'{t}:{s}:{d1[0]}:{d1[1]}:{d2[0]}:{d2[1]}'


def parse_lab(x):
    t, s, a, b, c, d = x.split(':')
    return t, int(s), (int(a), int(b)), (int(c), int(d))


# ---------------------------------------------------------------- monomials on up to three sites
def factors(spec):
    """Map the offsets of a spec to roles J, M, M2, M3; return (factor codes, [d of M, d of M2, d of M3])."""
    roles, dl = {(0, 0): J}, []
    fac = []
    for typ, d, s in spec:
        d = tuple(d)
        if d not in roles:
            if len(dl) == 3:
                raise ValueError(f'monomial on more than four sites: {spec}')
            roles[d] = (M, M2, M3)[len(dl)]
            dl.append(d)
        fac.append(f3(typ, roles[d], s))
    return fac, dl


def charges3(fac):
    q = [0, 0, 0, 0]
    for x in fac:
        if (x & 3) < 2:
            q[(x >> 3) & 3] += 1 if (x & 3) == C else -1
    return q


def adjoint3(fac):
    return [x ^ 1 if (x & 3) < 2 else x for x in reversed(fac)]


def apply_spec(ops, psi, phi, spec, rep):
    """(O psi, O^dag psi) for the monomial spec (uniform twist gauge coefficient, as fields_sym.SymOps.coef)."""
    nu, nd = ops.nu, ops.nd
    fac, dl = factors(spec)
    vecs = [rep[d] for d in dl]
    r = ops.cl.sites
    q = charges3(fac)
    ph = q[0] * r
    for (dv, _), qq in zip(vecs, q[1:]):
        ph = ph + qq * (r + dv)
    c0 = phi * np.exp(1j * ph @ ops.model.kappa)
    nb = vecs[0][1] if len(vecs) > 0 else None
    nb2 = vecs[1][1] if len(vecs) > 1 else None
    nb3 = vecs[2][1] if len(vecs) > 2 else None
    out = []
    for fl, s, cc in ((fac, (nu - 1, nd), False), (adjoint3(fac), (nu + 1, nd), True)):
        c = np.conj(c0) if cc else c0
        if ops.model.target(ops.K0, c) != ops.Kmap[s]:
            raise RuntimeError(f'monomial {spec}: target momentum differs from that of the electron')
        y = ops.vec(s)
        ops.G.apply_mono(ops.sec(nu, nd), ops.sec(*s), psi, y, np.ascontiguousarray(c, dtype=complex), fl,
                         None if nb is None else np.ascontiguousarray(nb, dtype=np.int32),
                         None if nb2 is None else np.ascontiguousarray(nb2, dtype=np.int32),
                         None if nb3 is None else np.ascontiguousarray(nb3, dtype=np.int32))
        out.append(y)
    return out[0], out[1]


# ---------------------------------------------------------------- (3) dressed-constituent products, (4) K of the strings
class HostVec:
    """Host image with the DVec interface used by pole_fields.host."""

    def __init__(self, x):
        self.x = np.ascontiguousarray(x, dtype=np.complex128)

    def to_numpy(self):
        return self.x.view(np.float64)


S_MONO = {0: [([f3(CD, J, DN), f3(C, J, UP)], 1.0)],                   # S^-_l = c^dag_{l dn} c_{l up}
          1: [([f3(NN, J, UP)], 0.5), ([f3(NN, J, DN)], -0.5)]}        # S^z_l
C_SPIN = {0: DN, 1: UP}                                                 # CM channels: c_{p dn} S^-_q, c_{p up} S^z_q


def zero_q(Ks):
    return int(np.argmin(np.linalg.norm(Ks, axis=1)))


class Img:
    """Host vectors in momentum sectors (keys (nup, ndn, iK)): monomial sums and H' = H - E0."""

    def __init__(self, ops):
        self.ops, self.G, self.m = ops, ops.G, ops.model

    def dv(self, key, x=None):
        v = self.G.DVec(2 * self.m.sector(*key).dim)
        if x is None:
            v.zero()
        else:
            v.from_numpy(np.ascontiguousarray(x, dtype=np.complex128).view(np.float64))
        return v

    def h(self, key, x):
        a, b = self.dv(key, x), self.dv(key)
        self.G.hmul(self.m.sector(*key), a, b, self.ops.U, -self.ops.E0)
        return pf.host(b)

    def mono(self, key, x, terms, coef):
        """sum_t w_t sum_j coef_j O_{t,j} x over the monomials (fac, w) of terms (same charges); (y, target key)."""
        dup = ddn = 0
        for fc in terms[0][0]:
            d = {C: -1, CD: 1}.get(fc & 3, 0)
            if (fc >> 2) & 1:
                ddn += d
            else:
                dup += d
        tk = (key[0] + dup, key[1] + ddn, self.m.target(key[2], coef))
        a, y = self.dv(key, x), 0
        for fac, w in terms:
            b = self.dv(tk)
            self.G.apply_mono(self.m.sector(*key), self.m.sector(*tk), a, b, np.ascontiguousarray(coef, dtype=complex),
                              fac)
            y = y + w * pf.host(b)
        return y, tk


def cm_images(ops, psi, phi, iq, ch, order=2):
    """Images (R, A) of the products (ad^m c_{k-q,s}) (ad^n S_q), m, n <= order, ad X = [H, X], for the channel ch
    (0: c_{dn} S^-, 1: c_{up} S^z): R = F M psi, A = M^dag F^dag psi with F^dag = (-1)^m ad^m c^dag and
    M^dag = (-1)^n ad^n S_q^dag. Uses ad^m X psi = H'^m X psi and ad^m X = sum_i C(m, i) (-1)^i H'^(m-i) X H'^i."""
    from math import comb
    I, r = Img(ops), ops.cl.sites
    sq = np.exp(-1j * r @ ops.model.Ks[iq])
    cfac = [f3(C, J, C_SPIN[ch])]
    cc = ops.coef(phi * np.exp(1j * r @ ops.model.Ks[iq]), cfac)       # c_{k-q} (twist gauge of fs.SymOps.coef)
    S = S_MONO[ch]
    Sd = [(adjoint3(fc), w) for fc, w in S]
    k0, x = (ops.nu, ops.nd, ops.K0), pf.host(psi)
    y, ku = I.mono(k0, x, S, sq)                                      # u_l = H'^l S psi
    u = [y]
    for _ in range(2 * order):
        u.append(I.h(ku, u[-1]))
    v = []                                                             # v[l][j] = H'^j c u_l
    for ul in u:
        y, kv = I.mono(ku, ul, [(cfac, 1.0)], cc)
        hv = [y]
        for _ in range(order):
            hv.append(I.h(kv, hv[-1]))
        v.append(hv)
    del u
    y, kz = I.mono(k0, x, [(adjoint3(cfac), 1.0)], np.conj(cc))      # z_l = H'^l c^dag psi
    z = [y]
    for _ in range(2 * order):
        z.append(I.h(kz, z[-1]))
    w = []                                                             # w[l][j] = H'^j S^dag z_l
    for zl in z:
        y, ky = I.mono(kz, zl, Sd, np.conj(sq))
        hy = [y]
        for _ in range(order):
            hy.append(I.h(ky, hy[-1]))
        w.append(hy)
    del z
    nu, nd = ops.nu, ops.nd
    if kv != (nu - 1, nd, ops.Kmap[(nu - 1, nd)]) or ky != (nu + 1, nd, ops.Kmap[(nu + 1, nd)]):
        raise RuntimeError(f'CM q {iq} ch {ch}: target sectors {kv}, {ky} differ from those of the electron')
    out = {}
    for m in range(order + 1):
        for n in range(order + 1):
            R = sum(comb(m, i) * (-1) ** i * v[n + i][m - i] for i in range(m + 1))
            A = (-1) ** (m + n) * sum(comb(n, i) * (-1) ** i * w[m + i][n - i] for i in range(n + 1))
            out[(m, n)] = (R, A)
    return out


_CM = {}


def cm_field(ops, psi, phi, iq, ch, m, n):
    """One CM field; the nine (m, n) of a (q, channel) are computed together and cached (labels come grouped)."""
    key = (phi.tobytes(), iq, ch)
    if _CM.get('key') != key:
        _CM.clear()
        _CM['img'] = cm_images(ops, psi, phi, iq, ch)
        _CM['key'] = key
        keep = {(a, b, K) for (a, b), K in ops.Kmap.items()}
        ops.model._secs = {k: v for k, v in ops.model._secs.items() if k in keep}   # free the intermediate sectors
    R, A = _CM['img'][(m, n)]
    return HostVec(R), HostVec(A)


def kp_field(ops, psi, phi, spec, rep):
    """K = [., H] (pole_fields.kpsi) of a monomial field."""
    uR, uA = apply_spec(ops, psi, phi, spec, rep)
    nR = ops.sec(ops.nu - 1, ops.nd).dim
    kx = pf.kpsi(ops, np.concatenate([pf.host(uR), pf.host(uA)]), ops.E0)
    return HostVec(kx[:nR]), HostVec(kx[nR:])


_REP = {}


def build_field(ops, psi, phi, lab, offs):
    t, s, d1, d2 = lab
    rep = _REP[id(ops.cl)]
    if t in ('c', 'd'):
        return ops.mono(psi, phi, t)
    if t in pf.TYPES or t in T5:
        d = d1
        return ops.mono(psi, phi, t, d, rep[tuple(d)][1])
    if t == 'cm':
        return cm_field(ops, psi, phi, d1[0], s // 9, (s % 9) // 3, s % 3)
    if t == 'kp':
        return kp_field(ops, psi, phi, mono_spec('p2', s, d1, d2), rep)
    d3 = step(ops.cl, rep, d2, NNV[s & 3]) if t == 'p4' else None
    return apply_spec(ops, psi, phi, mono_spec(t, s, d1, d2, d3), rep)


def op_metric_small(X, P, nR, ch=1 << 19):
    return _OP_METRIC(X, P, nR, ch)


_OP_METRIC = pf.op_metric


def install():
    pf.build_field = build_field
    pf.op_metric = op_metric_small


# ---------------------------------------------------------------- run
def run(cl, U, nu, nd, a, log=print):
    install()
    model = sd.SymModel(cl)
    model.load()
    ops = fs.SymOps(model, U, nu, nd)
    E0, psi, K0, mu, gap, EK = fs.ground(model, U, nu, nd, log, getattr(a, 'allow_degenerate', False))
    ops.K0, ops.E0 = K0, E0
    offs, rep = offsets_map(cl)
    _REP[id(cl)] = rep
    labs = field_list(cl)
    fam = {}
    for t, *_ in labs:
        k = t if t in ('p1', 'p2', 'p3', 'p4', 'pb', 'kp', 'cm') else ('W5' if t in T5 else 'W')
        fam[k] = fam.get(k, 0) + 1
    log(f'  fields: ' + ', '.join(f'{k} {v}' for k, v in fam.items()) + f' (total {len(labs)})')
    out = dict(N=cl.N, sites=cl.sites, ks=cl.ks, eps=cl.eps, theta=cl.theta, tp=cl.tp, U=U, nup=nu, ndn=nd, E0=E0, mu=mu,
               ritz_gap=gap, labs=np.array([lab_str(x) for x in labs]), sym=True, Ks=model.Ks, kappa=model.kappa,
               gs_K=K0, sector_E0=EK)
    ks = list(range(cl.N)) if a.ks is None else list(a.ks)
    out['kidx'] = np.array(ks)
    a.kw, a.krylov = False, 0
    for ik in ks:
        phi = np.exp(-1j * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
        ops.set_k(phi)
        log(f'  k={np.round(cl.ks[ik] / np.pi, 3)}pi: sectors R {ops.sec(nu - 1, nd).dim}, A {ops.sec(nu + 1, nd).dim}')
        r = pf.run_k(ops, psi, E0, mu, phi, labs, offs, a, log)
        for side, (al, be, n2) in zip('mp', r['chains']):
            out[f'al_{side}_{ik}'], out[f'be_{side}_{ik}'], out[f'n2_{side}_{ik}'] = al, be, n2
        out[f'S_{ik}'], out[f'B_{ik}'] = r['S'], r['B']
        for key in ('s', 'R', 'share', 'lam', 'V2', 'ds50', 'dR50', 'g', 'norm', 'rayleigh', 'resid'):
            out[f'pole_{key}_{ik}'] = np.array([p[key] for p in r['poles']])
        pf.save_phi_keys(out, ik, r['poles'])
        if getattr(a, 'save_each', None):
            a.save_each(out)
    del psi
    return out


# ---------------------------------------------------------------- analysis
def families(labs):
    t = [parse_lab(x)[0] for x in labs]
    W = [i for i, x in enumerate(t) if x in ('c', 'd') + pf.TYPES]
    W5 = [i for i, x in enumerate(t) if x in T5]
    P1 = [0, 1] + [i for i, x in enumerate(t) if x == 'p1']
    P2 = [i for i, x in enumerate(t) if x == 'p2']
    P2s = [i for i, x in enumerate(t) if x == 'p2' and parse_lab(labs[i])[1] >= 4]   # spin-flip strings only
    P3 = [i for i, x in enumerate(t) if x == 'p3']
    P4 = [i for i, x in enumerate(t) if x == 'p4']
    P4s = [i for i in P4 if parse_lab(labs[i])[1] >> 2 == 0]                    # the alternating strings only
    PB = [i for i, x in enumerate(t) if x == 'pb']
    base = sorted(set(P1 + W + W5))
    allp = sorted(set(base + P2 + P3))
    new = {'ALL+PB': sorted(set(allp + PB)), 'ALL+P4s': sorted(set(allp + P4s)), 'ALL+P4': sorted(set(allp + P4)),
           'ALL+P4+PB': sorted(set(allp + P4 + PB))} if P4 or PB else {}
    KP = [i for i, x in enumerate(t) if x == 'kp']
    CM = [i for i, x in enumerate(t) if x == 'cm']
    CM1 = [i for i in CM if max(divmod(parse_lab(labs[i])[1] % 9, 3)) <= 1]   # m, n <= 1
    if KP or CM:
        new |= {'ALL+KP2s': sorted(set(allp + KP)), 'W+CM1': W + CM1, 'W+CM': W + CM, 'ALL+CM1': sorted(set(allp + CM1)),
                'ALL+CM': sorted(set(allp + CM)), 'ALL+KP2s+CM': sorted(set(allp + KP + CM)),
                'EVERY': list(range(len(labs)))}
    return new | {'W': W, 'W+W5': W + W5, 'P1': P1, 'P1+W': sorted(set(P1 + W)), 'P1+W+W5': base,
            'P1+W+W5+P2s': sorted(set(base + P2s)), 'P1+W+W5+P2': sorted(set(base + P2)),
            'W+P2s': W + P2s, 'W+P3': W + P3, 'P1+W+W5+P3': sorted(set(base + P3)),
            'P1+W+W5+P2+P3': sorted(set(base + P2 + P3))}


def combos(labs):
    """Real transforms T (fields x set) for sets of combined fields: W + the exciton patterns of Eq. (24) per spin (X24)
    or summed over the spin as in Eq. (24) (X24s): n_a (1 - n_b) = n_a - n_a n_b and (1 - n_a) n_b = n_b - n_a n_b."""
    P = [parse_lab(x) for x in labs]
    ix = {(t, s, d1, d2): i for i, (t, s, d1, d2) in enumerate(P)}
    W = [i for i, x in enumerate(P) if x[0] in ('c', 'd') + pf.TYPES]
    bonds = list(dict.fromkeys((d1, d2) for t, s, d1, d2 in P if t == 'p3'))
    cols_s, cols_ss = [], []
    for d1, d2 in bonds:
        for pat in (0, 1):
            tot = np.zeros(len(labs))
            for sp in (UP, DN):
                v = np.zeros(len(labs))
                v[ix[('p3', sp | pat << 1, d1, d2)]] += 1.0
                v[ix[('p3', sp | 2 << 1, d1, d2)]] -= 1.0
                cols_s.append(v)
                tot += v
            cols_ss.append(tot)
    E = np.zeros((len(labs), len(W)))
    E[W, np.arange(len(W))] = 1.0
    out = {}
    if bonds:
        out['W+X24'] = np.hstack([E, np.array(cols_s).T])
        out['W+X24s'] = np.hstack([E, np.array(cols_ss).T])
    return out


def _unit_norm(Ss, Bs):
    """Rescale the fields to unit norm before the relative eigenvalue cut (content is invariant under the rescaling,
    but the CM fields carry up to four powers of H' and would otherwise push the other fields below the cut)."""
    Ss = (Ss + Ss.conj().T) / 2
    d = np.sqrt(np.clip(np.real(np.diag(Ss)), 0, None))
    nz = d > 1e-14 * max(d.max(), 1e-300)
    Ss, Bs, d = Ss[np.ix_(nz, nz)], Bs[nz], d[nz]
    return Ss / np.outer(d, d), Bs / d[:, None]


def content_T(S, B, T, cut=1e-8):
    Ss, Bs = T.T @ S @ T, T.T @ B
    Ss, Bs = _unit_norm(Ss, Bs)
    sv, U = np.linalg.eigh(Ss)
    keep = sv > cut * sv.max()
    Y = (U[:, keep] / np.sqrt(sv[keep])).conj().T @ Bs
    return np.real(np.sum(np.abs(Y) ** 2, axis=0)), int(keep.sum())


def content_rank(S, B, idx, cut=1e-8):
    Ss, Bs = S[np.ix_(idx, idx)], B[idx]
    Ss, Bs = _unit_norm(Ss, Bs)
    sv, U = np.linalg.eigh(Ss)
    keep = sv > cut * sv.max()
    Y = (U[:, keep] / np.sqrt(sv[keep])).conj().T @ Bs
    return np.real(np.sum(np.abs(Y) ** 2, axis=0)), int(keep.sum())


def measure_chain(P, W, nmax):
    """Lanczos coefficients (a, b) of the discrete measure sum_n W_n delta(x - P_n) (full reorthogonalization)."""
    w = np.sqrt(W / W.sum())
    V = np.zeros((min(nmax, len(P)), len(P)))
    a, b = [], []
    v = w.copy()
    for n in range(V.shape[0]):
        V[n] = v
        u = P * v
        a.append(v @ u)
        u -= a[-1] * v + (b[-1] * V[n - 1] if n else 0)
        u -= V[:n + 1].T @ (V[:n + 1] @ u)
        nb = np.linalg.norm(u)
        if nb < 1e-10:
            break
        b.append(nb)
        v = u / nb
    return np.array(a), np.array(b[:len(a) - 1])


def chain_content(r, ik, s, nmax=1200):
    """Cumulative content of Psi = Q (s - K)^{-1} l_0 in the electron's chain K_n (n = 1, 2, ...)."""
    ch = [(r[f'al_{x}_{ik}'], r[f'be_{x}_{ik}'], float(r[f'n2_{x}_{ik}'])) for x in 'mp']
    P, W = pf.gpoles(ch, float(r['mu']))
    a, b = measure_chain(P, W, nmax)
    import closure_fields as cf
    return cf.krylov_content(a, b, s)


def analyze(files, out=None):
    names0 = ('W', 'W+W5', 'P1+W', 'P1+W+W5', 'P1+W+W5+P2s', 'P1+W+W5+P2')
    names3 = ('W+P2s', 'W+P3', 'W+X24', 'W+X24s', 'P1+W+W5+P3', 'P1+W+W5+P2+P3')
    names4 = ('P1+W+W5+P2+P3', 'ALL+PB', 'ALL+P4s', 'ALL+P4', 'ALL+P4+PB')
    names5 = ('ALL+P4+PB', 'ALL+KP2s', 'W+CM1', 'W+CM', 'ALL+CM1', 'ALL+CM', 'ALL+KP2s+CM', 'EVERY')
    lines = [__doc__.strip().splitlines()[0], 'content of each pole; [chain] = content of the electron chain K_n at the '
             'rank n of the set (cut 1e-8); P2s = spin-flip strings only; X24(s) = Eq. (24) exciton patterns; ALL = '
             'P1+W+W5+P2+P3; P4s = alternating length-3 strings only; KP2s = K of the P2 spin strings; CM(1) = '
             'products (ad^m c_{k-q})(ad^n S_q), m, n <= 2 (1); EVERY = all fields', '']
    for fn in sorted(files):
        r = dict(np.load(fn))
        fam = families(r['labs'])
        cmb = combos(r['labs'])
        names = names0 + (names3 if fam['W+P3'] != fam['W'] else ())
        if 'EVERY' in fam and getattr(analyze, 'new_only', False):
            names = ('W', 'P1+W+W5+P2+P3') + names5
        elif 'ALL+P4+PB' in fam and getattr(analyze, 'new_only', False):
            names = ('W', 'P1+W+W5+P2s') + names4
        elif 'ALL+P4+PB' in fam:
            names = names + names4[1:]
        x = 1 - (int(r['nup']) + int(r['ndn'])) / int(r['N'])
        lines.append(f'== {os.path.basename(fn)}  x = {x:.4f}; sets: ' + ', '.join(
            f'{k} {cmb[k].shape[1] if k in cmb else len(fam[k])}' for k in names))
        lines.append(f'  {"k/pi":>13s} {"s":>6s} {"share":>5s} | ' + ' | '.join(f'{k:>11s} [chain]' for k in names))
        for ik in r['kidx']:
            if f'S_{ik}' not in r:
                continue
            S, B = r[f'S_{ik}'], r[f'B_{ik}']
            kk = np.mod(r['ks'][ik] / np.pi + 1, 2) - 1
            res = {k: content_T(S, B, cmb[k]) if k in cmb else content_rank(S, B, fam[k]) for k in names}
            for j, s in enumerate(r[f'pole_s_{ik}']):
                cc = chain_content(r, ik, s)
                cells = []
                for k in names:
                    c, n = res[k]
                    cells.append(f'{c[j]:5.3f} ({n:3d}) [{cc[min(n, len(cc)) - 1]:5.3f}]')
                lines.append(f'  ({kk[0]:+.2f},{kk[1]:+.2f}) {s:+6.2f} {r[f"pole_share_{ik}"][j]:5.2f} | ' + ' | '.join(cells))
            npol = len(r[f'pole_s_{ik}'])
            lines.append(f'    check: l_2 content in W {res["W"][0][npol]:.6f}')
    txt = '\n'.join(lines)
    print(txt)
    if out:
        with open(out, 'w') as fh:
            fh.write(txt + '\n')


# ---------------------------------------------------------------- tests
def test():
    """(1) K x of the two-site fields nd and sf lies in span(W + P1 + W5) (exact: [c_j n_m, H] has its H_0 part in P1 and
    its H_U part in W5); the residual checks the three-site monomials, their signs and twist phases. (2) Sum rule for the
    third role: sum over all b of n_{a dn} n_{b up} c_{j up} = n_{a dn} N_up c_{j up}, whose removal image is (nu - 1) and
    addition image nu times that of n_{a dn} c_{j up}. (3) Run + analyze on a small cluster."""
    install()
    for L1, L2, tw, tp, nu, nd in (((4, 0), (0, 2), (1 / 3, 1 / 2), -0.3, 3, 3), ((3, 0), (0, 3), (0.25, 0.6), -0.3, 4, 4)):
        cl = Cluster(L1, L2, twist=np.pi * np.array(tw), tp=tp)
        model = sd.SymModel(cl)
        model.load()
        ops = fs.SymOps(model, 8.0, nu, nd)
        E0, psi, K0, mu, gap, EK = fs.ground(model, 8.0, nu, nd, lambda s: None, allow_degenerate=True)
        ops.K0, ops.E0 = K0, E0
        offs, rep = offsets_map(cl)
        _REP[id(cl)] = rep
        labs = field_list(cl)
        span = [lab for lab in labs if lab[0] not in ('p2', 'p3', 'p4', 'pb', 'kp', 'cm')]
        p3 = [lab for lab in labs if lab[0] == 'p3']
        p4b = [lab for lab in labs if lab[0] in ('p4', 'pb')]
        worst1 = worst2 = worst3 = worst4 = worst5 = 0.0
        new3, new4 = [], []
        paths = string_paths(cl, rep)
        for ik in range(cl.N):
            phi = np.exp(-1j * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
            ops.set_k(phi)
            nR = ops.sec(nu - 1, nd).dim
            X = np.array([np.concatenate([pf.host(u) for u in build_field(ops, psi, phi, lab, offs)]) for lab in span])
            tests = [lab for lab in labs if lab[0] in ('nd', 'sf')][:4]
            Kx = np.array([pf.kpsi(ops, np.concatenate([pf.host(u) for u in build_field(ops, psi, phi, lab, offs)]), E0)
                           for lab in tests])
            S, B = _OP_METRIC(X, Kx, nR)
            Snorm, _ = _OP_METRIC(Kx, Kx[:1], nR)
            norms = np.real(np.diag(Snorm))
            sv, Uv = np.linalg.eigh((S + S.conj().T) / 2)
            keep = sv > 1e-11 * sv.max()
            Y = (Uv[:, keep] / np.sqrt(sv[keep])).conj().T @ B
            cont = np.sum(np.abs(Y) ** 2, axis=0).real / norms
            worst1 = max(worst1, np.abs(1 - cont).max())
            # (2) sum rule for role 2
            for a_ in [d for d, _, _ in offs][:3]:
                a_ = tuple(a_)
                tot = None
                for b_ in [(0, 0)] + [tuple(d) for d, _, _ in offs]:
                    spec = [(NN, a_, DN), (NN, b_, UP), (C, (0, 0), UP)]
                    uR, uA = apply_spec(ops, psi, phi, spec, rep)
                    v = (pf.host(uR), pf.host(uA))
                    tot = v if tot is None else (tot[0] + v[0], tot[1] + v[1])
                rR, rA = (pf.host(u) for u in apply_spec(ops, psi, phi, [(NN, a_, DN), (C, (0, 0), UP)], rep))
                sc = max(np.abs(rR).max(), np.abs(rA).max(), 1e-300)
                worst2 = max(worst2, np.abs(tot[0] - (nu - 1) * rR).max() / sc, np.abs(tot[1] - nu * rA).max() / sc)
            # (4) P3: n_{x,-s} written as c^dag_{x,-s} c_{x,-s} next to the hop gives the same field; fraction of each P3
            # field outside span(W + P1 + W5 + P2)
            X3 = []
            for lab in p3:
                t, s, d1, d2 = lab
                sp, pat, sb = s & 1, s >> 1, 1 - (s & 1)
                alt = ([(CD, d1, sp)] + ([(CD, d1, sb), (C, d1, sb)] if pat in (0, 2) else []) + [(C, d2, sp)]
                       + ([(CD, d2, sb), (C, d2, sb)] if pat in (1, 2) else []) + [(C, (0, 0), UP)])
                u = [pf.host(v) for v in build_field(ops, psi, phi, lab, offs)]
                w = [pf.host(v) for v in apply_spec(ops, psi, phi, alt, rep)]
                sc = max(np.abs(u[0]).max(), np.abs(u[1]).max(), 1e-300)
                worst3 = max(worst3, np.abs(u[0] - w[0]).max() / sc, np.abs(u[1] - w[1]).max() / sc)
                X3.append(np.concatenate(u))
            # (5) role 3: sum over every site b of n_{b up} S^+_{a1} S^-_{a2} c_{j up} = N_up (...) (b on j, a1, a2 gives
            # three-site monomials, the rest four-site ones); and a P4 string equals its reordering (roles permuted)
            for a1, a2, i3 in paths[:3]:
                X0 = spin_op(1, a1) + spin_op(-1, a2) + [(C, (0, 0), UP)]
                tot = None
                for b_ in [(0, 0)] + [tuple(d) for d, _, _ in offs]:
                    for spec in ([(NN, b_, UP)] + X0, [(CD, b_, UP), (C, b_, UP)] + X0):
                        v = [pf.host(u) for u in apply_spec(ops, psi, phi, spec, rep)]
                        tot = v if tot is None else [tot[0] + v[0], tot[1] + v[1]]
                rR, rA = (pf.host(u) for u in apply_spec(ops, psi, phi, X0, rep))
                sc = max(np.abs(rR).max(), np.abs(rA).max(), 1e-300)
                worst4 = max(worst4, np.abs(tot[0] - 2 * (nu - 1) * rR).max() / sc,
                             np.abs(tot[1] - 2 * nu * rA).max() / sc)
                a3 = step(cl, rep, a2, NNV[i3])
                f0 = mono_spec('p4', 0, a1, a2, a3)
                fr = spin_op(-1, a3) + [(C, (0, 0), DN)] + spin_op(1, a2) + spin_op(-1, a1)
                u = [pf.host(v) for v in apply_spec(ops, psi, phi, f0, rep)]
                w = [pf.host(v) for v in apply_spec(ops, psi, phi, fr, rep)]
                sc = max(np.abs(u[0]).max(), np.abs(u[1]).max(), 1e-300)
                worst5 = max(worst5, np.abs(u[0] - w[0]).max() / sc, np.abs(u[1] - w[1]).max() / sc)
            if p4b and ik < 2:
                Xa = np.concatenate([X, np.array([np.concatenate([pf.host(u) for u in build_field(ops, psi, phi, lab,
                                                                                                    offs)])
                                                  for lab in labs if lab[0] in ('p2', 'p3')])])
                X4 = np.array([np.concatenate([pf.host(u) for u in build_field(ops, psi, phi, lab, offs)])
                               for lab in p4b])
                Sa, _ = _OP_METRIC(Xa, Xa[:1], nR)
                sva = np.linalg.eigvalsh((Sa + Sa.conj().T) / 2)
                S4, _ = _OP_METRIC(np.concatenate([Xa, X4]), X4[:1], nR)
                sv4 = np.linalg.eigvalsh((S4 + S4.conj().T) / 2)
                new4.append(int((sv4 > 1e-11 * sv4.max()).sum()) - int((sva > 1e-11 * sva.max()).sum()))
            if X3 and ik < 3:
                X3 = np.array(X3)
                Xb = np.concatenate([X, np.array([np.concatenate([pf.host(u) for u in build_field(ops, psi, phi, lab,
                                                                                                    offs)])
                                                  for lab in labs if lab[0] == 'p2'])])
                S, B = _OP_METRIC(Xb, X3, nR)
                Sn, _ = _OP_METRIC(X3, X3[:1], nR)
                sv, Uv = np.linalg.eigh((S + S.conj().T) / 2)
                keep = sv > 1e-11 * sv.max()
                Y = (Uv[:, keep] / np.sqrt(sv[keep])).conj().T @ B
                outside = 1 - np.sum(np.abs(Y) ** 2, axis=0).real / np.real(np.diag(Sn))
                S3, _ = _OP_METRIC(np.concatenate([Xb, X3]), X3[:1], nR)
                sv3 = np.linalg.eigvalsh((S3 + S3.conj().T) / 2)
                new3.append((np.median(outside), int((sv3 > 1e-11 * sv3.max()).sum()) - int(keep.sum())))
        print(f'{cl.name()} ({nu},{nd}): {len(labs)} fields ({len(p3)} P3, {len(p4b)} P4+PB); 1 - content of K(nd, sf) '
              f'in W+P1+W5: {worst1:.1e}; role-2 sum rule: {worst2:.1e}; P3 n vs c^dag c: {worst3:.1e}; P3 outside '
              f'W+P1+W5+P2 (median, added rank) per k: ' + ', '.join(f'{m:.2f} (+{n})' for m, n in new3)
              + f'; role-3 sum rule: {worst4:.1e}; P4 reordered: {worst5:.1e}; P4+PB added rank per k: '
              + ', '.join(f'+{n}' for n in new4), flush=True)

    class P:
        m, w0, share, emax, maxpoles, nacc, ks, allow_degenerate = 300, 0.3, 0.15, 5.0, 3, 2, None, True
    cl = Cluster((4, 0), (0, 2), twist=np.pi * np.array((1 / 3, 1 / 2)), tp=-0.3)
    r = run(cl, 8.0, 3, 3, P, log=lambda s: None)
    fn = os.path.join(os.environ.get('TMPDIR', '/tmp'), 'else_pairs_test.npz')
    np.savez_compressed(fn, **r)
    analyze([fn])


def test_cm():
    """CM and KP fields: (1) Leibniz rules ad(cS) = (ad c) S + c (ad S) and ad^2(cS) = (ad^2 c) S + 2 (ad c)(ad S) +
    c ad^2 S against K = -ad (pole_fields.kpsi) on the images; (2) the bare products (m = n = 0) lie in span(W + P1)
    (content 1); (3) KP equals kpsi of the P2 field; added rank of KP2s and CM beyond the other families."""
    install()
    for L1, L2, tw, tp, nu, nd in (((4, 0), (0, 2), (1 / 3, 1 / 2), -0.3, 3, 3), ((3, 0), (0, 3), (0.25, 0.6), -0.3, 4, 4)):
        cl = Cluster(L1, L2, twist=np.pi * np.array(tw), tp=tp)
        model = sd.SymModel(cl)
        model.load()
        ops = fs.SymOps(model, 8.0, nu, nd)
        E0, psi, K0, mu, gap, EK = fs.ground(model, 8.0, nu, nd, lambda s: None, allow_degenerate=True)
        ops.K0, ops.E0 = K0, E0
        offs, rep = offsets_map(cl)
        _REP[id(cl)] = rep
        labs = field_list(cl)
        base = [lab for lab in labs if lab[0] in ('c', 'd', 'p1') or lab[0] in pf.TYPES]
        rest = [lab for lab in labs if lab[0] not in ('kp', 'cm')]
        new = [lab for lab in labs if lab[0] in ('kp', 'cm')]
        lei1 = lei2 = cont0 = 0.0
        ranks = []
        iq0 = zero_q(model.Ks)
        for ik in range(2):
            phi = np.exp(-1j * cl.sites @ cl.ks[ik]) / np.sqrt(cl.N)
            ops.set_k(phi)
            nR = ops.sec(nu - 1, nd).dim
            img = lambda o, mn: np.concatenate(o[mn])
            Xb = np.array([np.concatenate([pf.host(u) for u in build_field(ops, psi, phi, lab, offs)]) for lab in base])
            for iq in [q for q in range(cl.N) if q != iq0][:3]:
                for ch in (0, 1):
                    o = cm_images(ops, psi, phi, iq, ch)
                    x00 = img(o, (0, 0))
                    k1 = pf.kpsi(ops, x00, E0)
                    k2 = pf.kpsi(ops, k1, E0)
                    sc1, sc2 = max(np.abs(k1).max(), 1e-300), max(np.abs(k2).max(), 1e-300)
                    lei1 = max(lei1, np.abs(img(o, (1, 0)) + img(o, (0, 1)) + k1).max() / sc1)
                    lei2 = max(lei2, np.abs(img(o, (2, 0)) + 2 * img(o, (1, 1)) + img(o, (0, 2)) - k2).max() / sc2)
                    S, B = _OP_METRIC(Xb, x00[None, :], nR)
                    Sn, _ = _OP_METRIC(x00[None, :], x00[None, :], nR)
                    sv, Uv = np.linalg.eigh((S + S.conj().T) / 2)
                    keep = sv > 1e-11 * sv.max()
                    Y = (Uv[:, keep] / np.sqrt(sv[keep])).conj().T @ B
                    cont0 = max(cont0, abs(1 - np.sum(np.abs(Y) ** 2).real / Sn[0, 0].real))
            Xr = np.array([np.concatenate([pf.host(u) for u in build_field(ops, psi, phi, lab, offs)]) for lab in rest])
            Xn = np.array([np.concatenate([pf.host(u) for u in build_field(ops, psi, phi, lab, offs)]) for lab in new])
            rk = []
            for X in (Xr, np.concatenate([Xr, Xn])):
                Sx, _ = _OP_METRIC(X, X[:1], nR)
                sv = np.linalg.eigvalsh((Sx + Sx.conj().T) / 2)
                rk.append(int((sv > 1e-11 * sv.max()).sum()))
            ranks.append((rk[0], rk[1] - rk[0], len(new)))
        print(f'{cl.name()} ({nu},{nd}): Leibniz 1st {lei1:.1e}, 2nd {lei2:.1e}; 1 - content of bare products in W+P1 '
              f'{cont0:.1e}; rank of the other families + added by KP2s and CM (of n): '
              + ', '.join(f'{a} +{b} ({c})' for a, b, c in ranks), flush=True)


# ---------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['test', 'test_cm', 'run', 'analyze'])
    p.add_argument('files', nargs='*')
    p.add_argument('--L1', type=int, nargs=2, default=[4, 0])
    p.add_argument('--L2', type=int, nargs=2, default=[0, 4])
    p.add_argument('--bc', type=int, nargs=2, default=None)
    p.add_argument('--twist', type=float, nargs=2, default=None, help='boundary twist in units of pi')
    p.add_argument('--tp', type=float, default=-0.3)
    p.add_argument('--U', type=float, default=8.0)
    p.add_argument('--nsig', type=int, default=7)
    p.add_argument('--ndn', type=int, default=None)
    p.add_argument('--ks', type=int, nargs='+', default=None)
    p.add_argument('--m', type=int, default=400)
    p.add_argument('--w0', type=float, default=0.3)
    p.add_argument('--share', type=float, default=0.15)
    p.add_argument('--emax', type=float, default=1.5)
    p.add_argument('--maxpoles', type=int, default=3)
    p.add_argument('--nacc', type=int, default=3)
    p.add_argument('--allow-degenerate', action='store_true')
    p.add_argument('--phi', action='store_true', help='also build phi, the strongest Sigma_q~ pole above and below mu')
    p.add_argument('--out', default=None)
    p.add_argument('--new-only', action='store_true', help='analyze: only the P4/PB sets and their baselines')
    a = p.parse_args()
    if a.mode == 'test':
        test()
        return
    if a.mode == 'test_cm':
        test_cm()
        return
    if a.mode == 'analyze':
        analyze.new_only = a.new_only
        analyze(a.files, a.out)
        return
    tw = None if a.twist is None else np.pi * np.array(a.twist)
    cl = Cluster(tuple(a.L1), tuple(a.L2), bc=tuple(a.bc) if a.bc else (1, 1), twist=tw, tp=a.tp)
    nd = a.nsig if a.ndn is None else a.ndn
    print(f'{cl.name()} N={cl.N} ({a.nsig},{nd}) U={a.U} tp={a.tp} [else_pairs, momentum sectors]', flush=True)
    outdir = a.out or 'results/else_pairs'
    os.makedirs(outdir, exist_ok=True)
    nt = f'n{a.nsig}' if nd == a.nsig else f'n{a.nsig}_{nd}'
    tag = '' if a.ks is None else '_k' + '-'.join(str(k) for k in a.ks)
    fn = os.path.join(outdir, f'{cl.name()}_U{a.U:g}_{nt}{tag}.npz')
    a.save_each = lambda r: np.savez_compressed(fn, **r)
    r = run(cl, a.U, a.nsig, nd, a, log=lambda s: print(s, flush=True))
    np.savez_compressed(fn, **r)
    print(f'  saved {fn}', flush=True)


if __name__ == '__main__':
    main()
