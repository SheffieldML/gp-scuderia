"""Pieces shared by the framework adapters that have no GPy-style normalizer."""
import numpy as np


class UnsupportedByFramework(NotImplementedError):
    """The wire document describes something this framework cannot realise exactly.

    Carries a `refusal` attribute so the process runner treats it the same way as
    a loader's `Refused` (CIP-000D).
    """

    def __init__(self, reason):
        super().__init__(reason)
        self.refusal = reason


def target_transform(doc):
    """(shift, scale) such that the model is fitted to (y - shift) / scale.

    mean.constant c is equivalent to fitting y - c; normalizer.center and
    normalizer.standardize fit (y - mean) / std. The two are exclusive in 0.1.
    """
    if "mean" in doc and "normalizer" in doc:
        raise UnsupportedByFramework("mean and normalizer together are not in schema 0.1")
    if "normalizer" in doc:
        n = doc["normalizer"]
        return float(n["mean"]), float(n.get("std", 1.0))
    if "mean" in doc:
        if doc["mean"]["type"] != "mean.constant":
            raise UnsupportedByFramework("%s is not realised by this framework" % doc["mean"]["type"])
        return float(doc["mean"]["value"]), 1.0
    return 0.0, 1.0


def reference_from_transformed(doc, ll, mean, var, Xnew):
    """Map log p((y - shift)/scale) and its predictions back to the original scale."""
    shift, scale = target_transform(doc)
    n = np.asarray(doc["data"]["Y"], float).size
    ll = float(ll)
    if "normalizer" in doc:
        ll -= n * np.log(scale)          # Jacobian of the target transform
    return {
        "log_likelihood": ll,
        "Xnew": np.asarray(Xnew, float).tolist(),
        "mean": (np.asarray(mean, float).ravel() * scale + shift).tolist(),
        "var": (np.asarray(var, float).ravel() * scale ** 2).tolist(),
    }


def check_single_output_ftc_or(doc, allowed):
    approx = doc.get("approximation", "ftc")
    if approx not in allowed:
        raise UnsupportedByFramework("approximation '%s' is not realised by this framework" % approx)
    if doc["likelihood"]["type"] != "likelihoods.gaussian":
        raise UnsupportedByFramework(doc["likelihood"]["type"])
    return approx


def transformed_Y(doc):
    shift, scale = target_transform(doc)
    return (np.asarray(doc["data"]["Y"], float) - shift) / scale


def deep_frozen_noise(doc):
    """Validate a models.deep_gp document and return (eps, offsets) for its hidden-layer noise.

    eps is (S, N, E) with E the total hidden width, and offsets[ell] is where hidden layer ell's
    columns start; both are None for a one-layer model, whose ELBO is deterministic. A multi-layer
    model needs frozen noise (x-query.frozen_eps, with legacy x-reference.frozen_eps fallback):
    without it the ELBO is a Monte Carlo estimate and no deterministic reference exists
    (CIP-0008 checks 2 and 4). The refusals match GPc's.
    """
    layers = doc["layers"]
    if doc["likelihood"]["type"] != "likelihoods.gaussian":
        raise UnsupportedByFramework("deep_gp with %s" % doc["likelihood"]["type"])
    if layers[-1]["output_dim"] != 1:
        raise UnsupportedByFramework("deep_gp with a multi-output final layer")
    if np.any(np.asarray(layers[-1]["mean_map"]["weight"], float)):
        raise UnsupportedByFramework("non-zero mean map on the final deep_gp layer")
    if len(layers) == 1:
        return None, None
    q = doc.get("x-query") or {}
    ref = doc.get("x-reference") or {}
    eps_src = q if "frozen_eps" in q else ref
    if "frozen_eps" not in eps_src:
        raise UnsupportedByFramework("multi-layer deep_gp without frozen hidden-layer noise is a Monte Carlo estimate")
    widths = [layer["output_dim"] for layer in layers[:-1]]
    offsets = [int(o) for o in np.concatenate([[0], np.cumsum(widths)[:-1]])]
    N = len(doc["data"]["X"])
    eps = np.asarray(eps_src["frozen_eps"], float).reshape(-1, N, int(sum(widths)))
    return eps, offsets


def deep_reference(doc, Xnew, layer_marginals, layer_kl):
    """Doubly stochastic ELBO for a models.deep_gp document, shared by the framework adapters.

    layer_marginals(ell, H) -> (mean, var) of whitened sparse GP ell at H, including its mean map.
    layer_kl(ell) -> KL[q(v) || N(0, I)] for that layer. Hidden layers propagate
    H' = mean + sqrt(max(var, 0)) * eps, and the bound is the Gaussian data term averaged over
    the S frozen samples minus the sum of the layers' KLs (the same estimator as GPc's CDeepGp).
    A one-layer model has S = 1 and also returns the predictive mean and variance (noise included).
    """
    eps, offsets = deep_frozen_noise(doc)
    layers = doc["layers"]
    L = len(layers)
    X = np.asarray(doc["data"]["X"], float)
    Y = np.asarray(doc["data"]["Y"], float).reshape(-1, 1)
    sig2 = float(doc["likelihood"]["variance"])
    S = 1 if eps is None else eps.shape[0]
    data = 0.0
    for k in range(S):
        H = X
        for ell in range(L - 1):
            mu, var = layer_marginals(ell, H)
            e = eps[k][:, offsets[ell]:offsets[ell] + layers[ell]["output_dim"]]
            H = mu + np.sqrt(np.maximum(var, 0.0)) * e
        mu, var = layer_marginals(L - 1, H)
        data += np.sum(-0.5 * np.log(2 * np.pi * sig2) - 0.5 * ((Y - mu) ** 2 + var) / sig2)
    elbo = data / S - sum(layer_kl(ell) for ell in range(L))
    out = {"elbo": float(elbo), "Xnew": np.asarray(Xnew, float).tolist()}
    if L == 1:
        mu, var = layer_marginals(0, np.asarray(Xnew, float))
        out["mean"] = np.asarray(mu, float).ravel().tolist()
        out["var"] = (np.asarray(var, float).ravel() + sig2).tolist()
    return out
