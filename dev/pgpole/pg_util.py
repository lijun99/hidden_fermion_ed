"""Paths for dev/pgpole: puts the checkout's python/ on sys.path; RES = results/, OUT = results/pgpole/."""
import os
import sys

_up = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # checkout, or the remote run folder
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
if os.path.join(REPO, 'python') not in sys.path:
    sys.path.insert(0, os.path.join(REPO, 'python'))
RES = os.path.join(REPO, 'results')
OUT = os.path.join(RES, 'pgpole')
os.makedirs(OUT, exist_ok=True)
