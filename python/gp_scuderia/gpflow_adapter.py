"""GPflow adapter: wire document -> GPflow model, plus reference computation.

GPflow kernels carry their own variance, so the mapping is direct. GPR realises
`ftc`, SGPR realises `dtcvar` (the collapsed Titsias bound). GPflow has no FITC
or DTC, and its coregionalisation uses a switched likelihood that GPR cannot
marginalise, so those raise UnsupportedByFramework.
"""
import numpy as np
import tensorflow as tf
import gpflow
from ._common import (UnsupportedByFramework, check_single_output_ftc_or,
                      reference_from_transformed, transformed_Y)

_LEAF = {
    "kern.rbf": gpflow.kernels.SquaredExponential,
    "kern.matern32": gpflow.kernels.Matern32,
    "kern.matern52": gpflow.kernels.Matern52,
}


def _kern(node, d):
    t = node["type"]
    if t in ("kern.add", "kern.prod"):
        parts = [_kern(p, d) for p in node["parts"]]
        return (gpflow.kernels.Sum if t == "kern.add" else gpflow.kernels.Product)(parts)
    kw = {}
    if "active_dims" in node:
        kw["active_dims"] = list(node["active_dims"])
    if t in _LEAF:
        ls = node["lengthscale"]
        kw["lengthscales"] = ls if isinstance(ls, list) else float(ls)
        return _LEAF[t](variance=node["variance"], **kw)
    if t == "kern.white":
        return gpflow.kernels.White(variance=node["variance"], **kw)
    if t == "kern.bias":
        return gpflow.kernels.Constant(variance=node["variance"], **kw)
    if t == "kern.linear":
        return gpflow.kernels.Linear(variance=node["variance"], **kw)
    raise UnsupportedByFramework("GPflow adapter: %s" % t)


def _refuse_inference(doc):
    inf = doc.get("inference")
    if inf == "vi":
        raise UnsupportedByFramework("inference vi: this entry point is exact-only (reference handles vi, gradient does not)")
    if inf is not None:
        raise UnsupportedByFramework("inference %s is not realised by GPflow" % inf)


def from_wire(doc):
    _refuse_inference(doc)
    if "active_dims" in str(doc["kernel"]) and "coregionalize" in str(doc["kernel"]):
        raise UnsupportedByFramework("kern.coregionalize with mixed noise is not realised by GPflow GPR")
    approx = check_single_output_ftc_or(doc, ("ftc", "dtcvar"))
    d = doc["input_dim"]
    data = (tf.constant(np.array(doc["data"]["X"], float)), tf.constant(transformed_Y(doc)))
    kern = _kern(doc["kernel"], d)
    noise = doc["likelihood"]["variance"]
    if approx == "ftc":
        return gpflow.models.GPR(data, kern, noise_variance=noise)
    Z = np.array(doc["inducing_inputs"], float)
    return gpflow.models.SGPR(data, kern, inducing_variable=Z, noise_variance=noise)


def reference(doc, Xnew):
    if doc.get("inference") == "vi":
        return vi_reference(doc, Xnew)
    m = from_wire(doc)
    Xn = np.array(Xnew, float)
    mean, var = m.predict_y(tf.constant(Xn))
    ll = m.log_marginal_likelihood() if hasattr(m, "log_marginal_likelihood") else m.elbo()
    if isinstance(m, gpflow.models.SGPR):
        ll = m.elbo()
    return reference_from_transformed(doc, ll.numpy(), mean.numpy(), var.numpy(), Xn)


def _params(k, node, path, out):
    from .params import LEAF_PARAMS
    if "parts" in node:
        for i, (kp, n) in enumerate(zip(k.kernels, node["parts"])):
            _params(kp, n, "%s.parts.%d" % (path, i), out)
        return
    for name in LEAF_PARAMS[node["type"]]:
        out["%s.%s" % (path, name)] = k.lengthscales if name == "lengthscale" else k.variance


def _exact_probit(f):
    """Phi(f). GPflow's default probit link is (1 - 2e-3) Phi(f) + 1e-3, which is not the wire format."""
    return 0.5 * (1.0 + tf.math.erf(f / np.sqrt(2.0)))


def vi_from_wire(doc):
    """SVGP at the stored q (CIP-0001). The wire format carries no K_uu jitter, so callers run
    the model under vi_jitter()."""
    if doc.get("inference") != "vi":
        raise UnsupportedByFramework("vi_from_wire needs inference: vi")
    if doc.get("approximation") != "dtcvar":
        raise UnsupportedByFramework("vi with approximation %s: GPflow's full variational GP (VGP) is "
                                     "whitened only, so only dtcvar (SVGP) is realised" % doc.get("approximation"))
    v = doc["variational"]
    if v["whiten"]:
        raise UnsupportedByFramework("whiten: true depends on how K_uu is factorised and jittered; "
                                     "no convention is stated yet")
    lik = doc["likelihood"]
    if lik["type"] == "likelihoods.gaussian":
        likelihood = gpflow.likelihoods.Gaussian(lik["variance"])
    elif lik["type"] == "likelihoods.bernoulli":
        likelihood = gpflow.likelihoods.Bernoulli(invlink=_exact_probit)
    else:
        raise UnsupportedByFramework("vi with %s" % lik["type"])
    kern = _kern(doc["kernel"], doc["input_dim"])
    Z = np.array(doc["inducing_inputs"], float)
    return gpflow.models.SVGP(kern, likelihood, gpflow.inducing_variables.InducingPoints(Z), whiten=False,
                              q_mu=np.array(v["q_mean"], float)[:, None],
                              q_sqrt=np.array(v["q_chol"], float)[None])


def vi_jitter():
    return gpflow.config.as_context(gpflow.config.Config(jitter=1e-10))


def vi_reference(doc, Xnew):
    """{elbo, Xnew, mean, var, latent_mean} at the stored q: the bound and the predictive moments
    of y (and of f). Nothing is optimised."""
    m = vi_from_wire(doc)
    Xn = np.array(Xnew, float)
    data = (tf.constant(np.array(doc["data"]["X"], float)), tf.constant(np.array(doc["data"]["Y"], float)))
    with vi_jitter():
        elbo = m.elbo(data)
        mean, var = m.predict_y(tf.constant(Xn))
        fmean, _ = m.predict_f(tf.constant(Xn))
    return {"elbo": float(elbo), "Xnew": Xn.tolist(), "mean": mean.numpy().ravel().tolist(),
            "var": var.numpy().ravel().tolist(), "latent_mean": fmean.numpy().ravel().tolist()}


def gradient(doc):
    """dLL/d(wire parameter): autodiff to GPflow's unconstrained variable, then the chain rule
    back to the natural value through the parameter's own transform."""
    from .params import wire_paths
    wire_paths(doc)
    m = from_wire(doc)
    ps = {}
    _params(m.kernel, doc["kernel"], "kernel", ps)
    ps["likelihood.variance"] = m.likelihood.variance
    with tf.GradientTape(persistent=True) as tape:
        us = {k: p.unconstrained_variable for k, p in ps.items()}
        nat = {k: tf.convert_to_tensor(p) for k, p in ps.items()}
        ll = m.elbo() if isinstance(m, gpflow.models.SGPR) else m.log_marginal_likelihood()
    out = {}
    for k in ps:
        dll_du = tape.gradient(ll, us[k])
        dp_du = tape.gradient(nat[k], us[k])      # elementwise transforms: sum gives the diagonal
        g = np.atleast_1d((dll_du / dp_du).numpy())
        out[k] = g.tolist() if g.size > 1 else float(g[0])
    return out
