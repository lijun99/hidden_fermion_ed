"""Run dev/pole_fields.py with complex arithmetic forced on a real-hopping cluster.

pole_fields.py needs complex (twisted) clusters: its Bloch-phase fields are complex. A twist of (1, 1) (antiperiodic both ways)
or (0, 0) gives real hopping, so ed2d.Cluster picks real mode (cl.cplx = False) and pole_fields stops. This wrapper patches
Cluster to keep complex mode (bond amplitudes cast to complex, imaginary part zero) and then runs pole_fields.py unchanged.
Same arguments as pole_fields.py:
  python dev/pole_fields_cplx.py run --L1 4 0 --L2 0 4 --twist 1 1 --tp -0.3 --U 8 --nsig 6 [--ks ...] --out DIR
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_up = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # repo checkout (dev/ inside it) or, on the remote run folders, its parent
REPO = _up if os.path.isdir(os.path.join(_up, 'python')) else os.path.join(_up, 'hidden-fermion-ed')
sys.path.insert(0, os.path.join(REPO, 'python'))
import ed2d  # noqa: E402

_init = ed2d.Cluster.__init__


def _init_cplx(self, *args, **kw):
    _init(self, *args, **kw)
    if not self.cplx:
        self.cplx = True
        self.bonds = [(i, j, complex(s)) for i, j, s in self.bonds]


ed2d.Cluster.__init__ = _init_cplx
sys.argv[0] = os.path.join(HERE, 'pole_fields.py')
runpy.run_path(sys.argv[0], run_name='__main__')
