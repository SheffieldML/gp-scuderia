"""mlai adapter: wire document -> mlai.GP / mlai.SparseGP via mlai.gp_io."""
from mlai.gp_io import gp_from_wire, run_gp

from ._common import UnsupportedByFramework


def from_wire(doc):
    try:
        return gp_from_wire(doc)
    except NotImplementedError as e:
        raise UnsupportedByFramework(str(e)) from e


def reference(doc, Xnew):
    model = from_wire(doc)
    return run_gp(model, Xnew)
