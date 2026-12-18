"""Shared setup for dev/spinfermion: paths relative to the checkout, outputs in results/spinfermion, two small helpers.

Importing this module puts python/ and dev/ of the checkout on sys.path (released modules analyze_cf, analyze_compress_nb,
...; dev modules analyze_spinq_conv, ...). Inputs are read from results/ (the repository's results link)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
for p in (os.path.join(REPO, 'dev'), os.path.join(REPO, 'python'), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
OUT = os.path.join(REPO, 'results', 'spinfermion')
os.makedirs(OUT, exist_ok=True)


def level_poles(a, b, n):
    """Poles s_j and residues of Sigma^(n) = b_{n-1}^2 G^(n), from the continued-fraction coefficients a, b."""
    m = min(len(a) - n, len(b) - n + 1)
    if m < 1:
        return np.array([]), np.array([])
    A = np.array(a[n:n + m]); B = np.array(b[n:n + m - 1])
    T = np.diag(A) + np.diag(B, 1) + np.diag(B, -1)
    s, phi = np.linalg.eigh(T)
    return s, b[n - 1] ** 2 * phi[0] ** 2


def mu0(n, tp, L=600):
    """U = 0 Fermi energy of the infinite square lattice (t = 1, t') at filling n."""
    k = np.linspace(-np.pi, np.pi, L, endpoint=False)
    kx, ky = np.meshgrid(k, k)
    e = np.sort((-2 * (np.cos(kx) + np.cos(ky)) - 4 * tp * np.cos(kx) * np.cos(ky)).ravel())
    return e[int(round(n / 2 * e.size)) - 1]
