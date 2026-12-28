"""GPc entry point for the comparison harness (needs the gpc Python package)."""
import numpy as np

from ._common import UnsupportedByFramework


def _deep_reference(doc, Xnew):
    """A models.deep_gp document (CIP-0008): the bound is the ELBO, which GPc's objective reports negated."""
    from gpc import interchange as I
    model = I.from_wire(doc)
    q = doc.get("x-query") or {}
    ref = doc.get("x-reference") or {}
    eps_src = q if "frozen_eps" in q else ref
    if "frozen_eps" in eps_src:
        # CIP-0008 check 3: the hidden-layer noise is fixed, so the bound is deterministic
        model.set_frozen_eps(np.asarray(eps_src["frozen_eps"], dtype=float).reshape(-1, 1))
    out = I.reference(model, Xnew)
    out["elbo"] = out.pop("log_likelihood")
    if "frozen_eps" in eps_src:
        # the predictive draws its own samples (check 4); only the bound is reported under frozen noise
        out.pop("mean", None)
        out.pop("var", None)
    return out


def reference(doc, Xnew):
    from gpc import interchange as I
    from ._common import UnsupportedByFramework
    from .kernel_form import kernel_form, NotKernelForm
    if doc.get("type") == "models.deep_gp":
        return _deep_reference(doc, Xnew)
    if doc.get("inference") == "vi":
        # the single-layer reader has no variational model (CIP-0001 goldens); GPc refuses rather than errors
        raise UnsupportedByFramework("the GPc interchange reader has no inference: vi for %s" % doc.get("type"))
    if "integrate" in doc:
        raise UnsupportedByFramework("GPc fits hyperparameters by optimisation; it has no hyperparameter integration")
    if doc.get("mean", {}).get("type") == "mean.linear_basis":
        # GPc has a constant mean and bias and linear kernels only. A realisable Gaussian
        # prior on the coefficients is rewritten as an exact kernel (CIP-0009 / CIP-0016);
        # anything else raises UnsupportedByFramework. CInterchange also performs this
        # rewrite; the adapter keeps kernel_form so older gpc builds still see the same
        # document shape before from_wire.
        try:
            doc = kernel_form(doc)
        except NotKernelForm as e:
            raise UnsupportedByFramework(str(e))
    return I.reference(I.from_wire(doc), Xnew)


def _latent_op(name, doc):
    from gpc import interchange as I
    fn = getattr(I, name, None)
    if fn is None:
        raise UnsupportedByFramework("the installed gpc.interchange has no %s operation" % name)
    return fn(I.from_wire(doc))


def bound(doc):
    """CBayesGplvm: varDtcBound() is the bound without KL; the KL is reported separately."""
    return _latent_op("bound", doc)


def psi(doc):
    """psi0 (n), psi1 (n x m) and psi2 (m x m). GPc holds psi0 as an n x 1 matrix; the contract has a vector.
    Only that layout is converted, so any other wrong shape reaches the comparison and fails there."""
    out = dict(_latent_op("psi", doc))
    psi0 = np.asarray(out["psi0"], float)
    if psi0.shape == (len(doc["latent"]["mean"]), 1):
        out["psi0"] = psi0[:, 0]
    return out
