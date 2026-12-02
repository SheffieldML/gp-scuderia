"""GPc entry point for the comparison harness (needs the gpc Python package)."""
from ._common import UnsupportedByFramework


def _deep_reference(doc, Xnew):
    """A models.deep_gp document (CIP-0008): the bound is the ELBO, which GPc's objective reports negated."""
    from gpc import interchange as I
    from ._common import UnsupportedByFramework
    def has_linear(k):
        return k["type"] == "kern.linear" or any(has_linear(q) for q in k.get("parts", []))
    if any(has_linear(layer["kernel"]) for layer in doc["layers"]):
        raise UnsupportedByFramework("the GPc interchange reader has no kern.linear yet")
    import numpy as np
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
        # prior on the coefficients is rewritten as an exact kernel; anything else raises
        # UnsupportedByFramework.
        try:
            doc = kernel_form(doc)
        except NotKernelForm as e:
            raise UnsupportedByFramework(str(e))
        def has_linear(k):
            return k["type"] == "kern.linear" or any(has_linear(q) for q in k.get("parts", []))
        if has_linear(doc["kernel"]):
            raise UnsupportedByFramework("the GPc interchange reader has no kern.linear yet")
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
    return _latent_op("psi", doc)
