"""GPy adapter: oracle policy, harness entry points, and loader selection (CIP-000D).

The wire <-> GPy mapping lives in `gp_scuderia.loaders.gpy_loader` (or a host
module when configured). This file keeps the jitter conventions that make the
oracle reproducible, and the reference / gradient / bound harness surface.
"""
import contextlib
import functools
import importlib
import inspect
import os
import numpy as np
import GPy
from ._common import UnsupportedByFramework
from .linear_basis import polynomial_basis, reference as _lb_reference
from .loaders import Refused, WireExportError
from .loaders import gpy_loader as _fallback_loader

# Re-exports kept under their historical names (CIP-000D backward compatibility).
_BasisMean = _fallback_loader._BasisMean


def _as_unsupported(exc):
    """Map a loader Refused (or any refusal-bearing exception) to UnsupportedByFramework."""
    reason = getattr(exc, "refusal", None) or str(exc)
    return UnsupportedByFramework(reason)


def _resolve_loader():
    """Select host or fallback loader from GPSCUDERIA_LOADER_PROVIDER or auto-detect."""
    provider = os.environ.get("GPSCUDERIA_LOADER_PROVIDER", "auto").strip().lower()
    host_name = os.environ.get("GPSCUDERIA_LOADER_HOST", "gpy.interchange")
    host = None
    if provider != "fallback":
        try:
            host = importlib.import_module(host_name)
        except ImportError:
            host = None
    if provider == "host":
        if host is None:
            raise ImportError("loader provider=host but %s is not importable" % host_name)
        return host, "host"
    if provider == "fallback" or host is None:
        return _fallback_loader, "fallback"
    return host, "host"


_loader, PROVIDER = _resolve_loader()


def _wrap_refused(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Refused as e:
            raise _as_unsupported(e) from e
    return wrapper


_LIF = GPy.inference.latent_function_inference


def _accepts(cls, name):
    return name in inspect.signature(cls.__init__).parameters


# What the installed GPy can be told, so the oracle follows the document rather than GPy's historical
# numerical guards. Benchmark goldens record it (x-reference.oracle_features), and benchmarks use it to
# decide which `known` mismatches still apply. Older GPy releases lack these options and keep the guards.
FEATURES = sorted(f for f, ok in {
    "exact_jitter": _accepts(_LIF.ExactGaussianInference, "jitter"),
    "kuu_jitter": _accepts(_LIF.VarDTC, "const_jitter"),
}.items() if ok)

# GPy 1.13.2 adds this to the noise variance in exact inference and cannot be told otherwise.
LEGACY_EXACT_JITTER = 1e-8

# Jitters requested by convention(); empty means the installed GPy's own defaults.
_CONVENTION = {}


@contextlib.contextmanager
def convention(jitter):
    """Build the oracle with the jitters a golden records in x-reference.oracle_jitter.

    A golden made with GPy 1.13.2 then reproduces on any GPy release that can apply those jitters.
    None (a golden without the record) leaves the defaults in place.
    """
    if not jitter:
        yield
        return
    saved = dict(_CONVENTION)
    _CONVENTION.update(jitter)
    try:
        yield
    finally:
        _CONVENTION.clear()
        _CONVENTION.update(saved)


def _oracle_jitter_from_doc(doc):
    """Legacy x-reference.oracle_jitter, or structured x-reference.<id>.oracle.jitter (CIP-000E).

    Profiles may record different jitters. compare.py passes a document holding only the profile it
    compares against, so its record applies. When several remain, only the installed GPy's own profile
    can apply; without one the answer is None (GPy's defaults), never another profile's jitters.
    """
    ref = doc.get("x-reference") or {}
    if "oracle_jitter" in ref:
        return ref["oracle_jitter"]
    found = {}
    for pid, block in ref.items():
        if isinstance(block, dict):
            oracle = block.get("oracle")
            if isinstance(oracle, dict) and "jitter" in oracle:
                found[pid] = oracle["jitter"]
            elif "oracle_jitter" in block:
                found[pid] = block["oracle_jitter"]
    if len(found) == 1:
        return next(iter(found.values()))
    return found.get("gpy@" + GPy.__version__)


def _golden_convention(fn):
    """Run an entry point under the convention its document records (x-reference.oracle_jitter).

    The process runner (gp_scuderia.run) and the references pass the golden itself, so every benchmark
    and comparison rebuilds the oracle with the jitters that golden was made with. A document without
    the record, such as one whose x-reference has been removed, gets GPy's defaults."""
    @functools.wraps(fn)
    def wrapper(doc, *args, **kwargs):
        with convention(_oracle_jitter_from_doc(doc)):
            return fn(doc, *args, **kwargs)
    return wrapper


def oracle_jitter():
    """The jitters the installed GPy applies by default, for a golden's x-reference.oracle_jitter."""
    saved = dict(_CONVENTION)
    _CONVENTION.clear()
    try:
        return {"exact": getattr(_exact_inference(), "jitter", LEGACY_EXACT_JITTER),
                "vardtc_kuu": _vardtc_inference().const_jitter,
                "fitc_kuu": _fitc_inference().const_jitter}
    finally:
        _CONVENTION.clear()
        _CONVENTION.update(saved)


def _exact_inference():
    """Exact Gaussian inference. The convention's noise jitter if one is set; otherwise no jitter where
    GPy allows it (GPy 1.13.2 always adds LEGACY_EXACT_JITTER)."""
    jitter = _CONVENTION.get("exact")
    if "exact_jitter" in FEATURES:
        return _LIF.ExactGaussianInference(jitter=0.0 if jitter is None else jitter)
    if jitter not in (None, LEGACY_EXACT_JITTER):
        raise UnsupportedByFramework(
            "the installed GPy adds %g jitter to the noise variance and cannot be told otherwise; "
            "the golden was made with %g" % (LEGACY_EXACT_JITTER, jitter))
    return _LIF.ExactGaussianInference()


KUU_JITTER = None   # set to force a Kuu jitter on every GPy release, as the GP-LVM comparison needs


def _vardtc_inference():
    """VarDTC. Its Kuu jitter (also the precision floor) is the convention's value if one is set, else
    KUU_JITTER, else 1e-6 where GPy has the option; GPy 1.13.2 keeps its class default."""
    jitter = _CONVENTION.get("vardtc_kuu", KUU_JITTER)
    if jitter is None and "kuu_jitter" in FEATURES:
        jitter = 1e-6
    v = _LIF.VarDTC()
    if jitter is not None:
        v.const_jitter = jitter
    return v


def _fitc_inference():
    """FITC. Its Kuu jitter is the convention's value if one is set, else GPy's own default."""
    f = _LIF.FITC()
    jitter = _CONVENTION.get("fitc_kuu")
    if jitter is not None:
        f.const_jitter = jitter
    return f


def _inference_map():
    """Convention-aware inference factories passed into the loader's from_wire."""
    return {"exact": _exact_inference, "vardtc": _vardtc_inference, "fitc": _fitc_inference}


@_wrap_refused
def from_wire(doc, *, inference=None):
    """Build a GPy model via the selected loader, applying oracle inference factories by default."""
    return _loader.from_wire(doc, inference=_inference_map() if inference is None else inference)


@_wrap_refused
def to_wire(m):
    return _loader.to_wire(m)


def _latent_from_wire(doc):
    """models.bayesian_gplvm: GPy.models.BayesianGPLVM with the document's own q(X), Z and parameters."""
    if doc["type"] != "models.bayesian_gplvm":
        raise UnsupportedByFramework("GPy adapter: %s has no adapter path yet" % doc["type"])
    lat = doc["latent"]
    Z = np.array(doc["inducing_inputs"], float)
    kern = _fallback_loader._kern_from_wire(doc["kernel"], lat["dim"])
    # The collapsed bound uses the same 1e-6 Kuu jitter as the sparse regression reference (_vardtc_inference);
    # GPy's default is 1e-8, which would put the two 1.7e-3 apart at S -> 0.
    inference = _LIF.VarDTC(limit=3)   # GPy's own choice for this model
    inference.const_jitter = 1e-6
    # Everything goes to the constructor, which computes the bound and its gradients once. Setting a parameter
    # afterwards costs an update that depends on the GPy version, and GPy loses it if updates are off.
    return GPy.models.BayesianGPLVM(np.array(doc["data"]["Y"], float), lat["dim"],
                                    X=np.array(lat["mean"], float), X_variance=np.array(lat["variance"], float),
                                    kernel=kern, Z=Z, num_inducing=len(Z), inference_method=inference,
                                    likelihood=GPy.likelihoods.Gaussian(variance=doc["likelihood"]["variance"]))


def _kl(doc):
    mu, S = (np.array(doc["latent"][k], float) for k in ("mean", "variance"))
    return float(0.5 * np.sum(mu ** 2 + S - np.log(S) - 1.0))   # KL(q(X) || N(0, I))


@_golden_convention
def bound(doc):
    """Collapsed bound without KL, and the KL term. GPy folds -KL into log_likelihood, so we add it back."""
    m = _latent_from_wire(doc)
    kl = _kl(doc)
    return {"bound_without_kl": float(np.asarray(m.log_likelihood()).ravel()[0]) + kl, "kl": kl}


@_golden_convention
def psi(doc):
    """psi0 (n), psi1 (n x m), psi2 (m x m, summed over n) from GPy's own kernel statistics."""
    m = _latent_from_wire(doc)
    return {"psi0": m.kern.psi0(m.Z, m.X), "psi1": m.kern.psi1(m.Z, m.X), "psi2": m.kern.psi2(m.Z, m.X)}


def _integrate_reference(doc, Xnew):
    """Nested-Laplace hyperparameter integration (CIP-0007) with GPy's INLAHyperparameters.

    Returns the posterior moments the golden stores: latent_mean, latent_var (law of total
    variance over the design) and the hyperparameter means and standard deviations. GPy releases
    before CIP-0015 have no GPy.inference.hyperparameters; they refuse.
    """
    try:
        from GPy.inference.hyperparameters import INLAHyperparameters
    except ImportError:
        raise UnsupportedByFramework("this GPy has no GPy.inference.hyperparameters (INLA-style integration, GPy CIP-0015)")
    if doc["kernel"].get("parts") or doc["integrate"]["method"] != "nested_laplace":
        raise UnsupportedByFramework("GPy adapter: integrate is defined for a single kernel node in 0.1")
    inner = {k: v for k, v in doc.items() if k != "integrate"}
    m = from_wire(inner)
    for path in doc["integrate"]["target"]:
        head, name = path.split(".")
        if head != "kernel":
            raise UnsupportedByFramework("GPy adapter: integrate target %s (kernel parameters only)" % path)
        pr = doc["kernel"]["priors"][name]
        getattr(m.kern, name).set_prior(GPy.priors.LogGaussian(pr["mu"], pr["sigma"]), warning=False)
    inla = INLAHyperparameters(m, design="grid").fit()
    mean, var = inla.predict_noiseless(np.asarray(Xnew, float))
    summ = inla.hyperparameter_summary()
    hyper = {}
    for path in doc["integrate"]["target"]:
        name = path.split(".")[1]
        mu, sd = next(v for k, v in summ.items() if k.endswith(name))[:2]
        hyper[name] = {"mean": float(mu), "sd": float(sd)}
    return {"Xnew": np.asarray(Xnew, float).tolist(), "latent_mean": np.asarray(mean).ravel().tolist(),
            "latent_var": np.asarray(var).ravel().tolist(), "hyperparameters": hyper}


def _query_Xnew(doc, Xnew=None):
    """Prefer an explicit Xnew, then x-query, then legacy x-reference.Xnew (CIP-000E dual-read)."""
    if Xnew is not None:
        return np.array(Xnew, float)
    q = doc.get("x-query") or {}
    if "Xnew" in q:
        return np.array(q["Xnew"], float)
    ref = doc.get("x-reference") or {}
    if "Xnew" in ref:
        return np.array(ref["Xnew"], float)
    raise KeyError("no Xnew in arguments, x-query, or x-reference")


@_golden_convention
def reference(doc, Xnew):
    """Compute log-likelihood and predictive mean/variance for doc at Xnew."""
    if "integrate" in doc:
        return _integrate_reference(doc, Xnew)
    Xnew = np.array(Xnew, float)
    if doc.get("mean", {}).get("type") == "mean.linear_basis" and doc["mean"]["beta"]["mode"] != "fixed":
        return _linear_basis_reference(doc, Xnew)
    m = from_wire(doc)
    if doc["likelihood"]["type"] in _fallback_loader._NONGAUSS:
        return _laplace_reference(doc, m, Xnew)
    meta = None
    lik = doc["likelihood"]
    if lik["type"] == "likelihoods.mixed_gaussian":
        meta = {"output_index": Xnew[:, lik["output_index_column"]].astype(int)[:, None]}
    mean, var = m.predict(Xnew, Y_metadata=meta)
    ll = float(np.asarray(m.log_likelihood()).ravel()[0])
    if doc.get("normalizer", {}).get("type") == "normalizer.standardize":
        # GPy scores the standardized targets; the wire reports log p(y).
        Y = np.asarray(doc["data"]["Y"], float)
        ll -= Y.size * float(np.log(doc["normalizer"]["std"]))
    return {
        "log_likelihood": ll,
        "Xnew": Xnew.tolist(),
        "mean": mean.ravel().tolist(),
        "var": var.ravel().tolist(),
        "provider": PROVIDER,
    }


def _linear_basis_reference(doc, Xnew):
    """Estimated-beta modes (CIP-0009): GPy supplies K, K* and the noise; beta is handled here.

    GPy has no profiled, flat-prior or Gaussian-prior inference for a mean's coefficients,
    so the generalised-least-squares algebra of gp_scuderia.linear_basis runs on matrices
    taken from the GPy model. The kernel and noise code under test is GPy's.
    """
    if doc.get("approximation", "ftc") != "ftc" or doc["likelihood"]["type"] != "likelihoods.gaussian":
        raise UnsupportedByFramework("mean.linear_basis is exact Gaussian regression only in 0.1")
    node = doc["mean"]
    zero_mean = {k: v for k, v in doc.items() if k != "mean"}
    m = from_wire(zero_mean)
    X = np.asarray(doc["data"]["X"], float)
    Y = np.asarray(doc["data"]["Y"], float).ravel()
    noise = float(np.asarray(m.Gaussian_noise.variance).ravel()[0])   # NumPy 2 refuses float() of a size-1 array
    powers, beta = node["basis"]["powers"], node["beta"]
    r = _lb_reference(m.kern.K(X), noise, Y, polynomial_basis(X, powers), beta["mode"],
                      polynomial_basis(Xnew, powers), m.kern.K(X, Xnew), m.kern.Kdiag(Xnew),
                      prior_mean=beta.get("prior_mean"), prior_cov=beta.get("prior_cov"))
    return {"log_likelihood": float(r["log_likelihood"]), "Xnew": Xnew.tolist(),
            "mean": np.asarray(r["mean"]).ravel().tolist(),
            "var": (np.asarray(r["var"]).ravel() + noise).tolist()}


def _laplace_reference(doc, m, Xnew):
    """Latent Laplace moments from GPy; moments of y in closed form.

    GPy's own predictive variance of y is not usable for these likelihoods (nan for
    Bernoulli, negative for Poisson), so mean and var are derived here from the
    latent Gaussian N(mu, s2).
    """
    from scipy.stats import norm
    mu, s2 = (a.ravel() for a in m.predict_noiseless(Xnew))
    if doc["likelihood"]["type"] == "likelihoods.bernoulli":
        p = norm.cdf(mu / np.sqrt(1.0 + s2))
        mean, var = p, p * (1.0 - p)
    else:
        mean = np.exp(mu + 0.5 * s2)
        var = mean + mean ** 2 * np.expm1(s2)
    return {"log_likelihood": float(np.asarray(m.log_likelihood()).ravel()[0]), "Xnew": Xnew.tolist(),
            "mean": mean.tolist(), "var": var.tolist(),
            "latent_mean": mu.tolist(), "latent_var": s2.tolist()}


def _kern_gradients(k, node, path, out):
    """Collect GPy's analytic dLL/dparameter for the leaves of k, mirroring the wire tree."""
    from .params import LEAF_PARAMS
    if "parts" in node:
        for i, (kp, np_) in enumerate(zip(k.parts, node["parts"])):
            _kern_gradients(kp, np_, "%s.parts.%d" % (path, i), out)
        return
    for name in LEAF_PARAMS.get(node["type"], ()):
        g = np.asarray(getattr(k, "variances" if isinstance(k, GPy.kern.Linear) else name).gradient, float).ravel()   # natural (untransformed) units
        out["%s.%s" % (path, name)] = g.tolist() if isinstance(node[name], list) else float(g[0])


@_golden_convention
def gradient(doc):
    """The oracle: analytic dLL/d(wire parameter) from GPy, keyed by wire path (see params.py)."""
    from .params import wire_paths
    wire_paths(doc)              # raises UnsupportedByFramework outside the contract
    if doc.get("type") == "models.bayesian_gplvm":
        return _latent_gradient(doc)
    m = from_wire(doc)
    out = {}
    _kern_gradients(m.kern, doc["kernel"], "kernel", out)
    out["likelihood.variance"] = float(np.asarray(m.likelihood.variance.gradient).ravel()[0])
    return out


def _latent_gradient(doc):
    """Analytic gradient of bound_without_kl - kl for a Bayesian GP-LVM, in wire units."""
    m = _latent_from_wire(doc)
    out = {}
    _kern_gradients(m.kern, doc["kernel"], "kernel", out)
    out["likelihood.variance"] = float(np.asarray(m.likelihood.variance.gradient).ravel()[0])
    out["latent.mean"] = np.asarray(m.X.mean.gradient, float).tolist()
    out["latent.variance"] = np.asarray(m.X.variance.gradient, float).tolist()
    out["inducing_inputs"] = np.asarray(m.Z.gradient, float).tolist()
    return out


def _objective(doc):
    r = bound(doc)
    return r["bound_without_kl"] - r["kl"]


@_golden_convention
def gradient_fd(doc, rel_step=1e-6):
    """Central differences of this adapter's own log likelihood; independent of the analytic gradient."""
    from .params import wire_paths, perturbed
    out = {}
    latent = doc.get("type") == "models.bayesian_gplvm"
    for path, val in wire_paths(doc):
        if latent and isinstance(val, list) and val and isinstance(val[0], list):
            g = []
            for i, row in enumerate(val):
                gr = []
                for j, v in enumerate(row):
                    h = 10 * rel_step * max(abs(v), 1.0)   # coordinates may be near zero: a relative step would be round-off limited
                    gr.append((_objective(perturbed(doc, path, h, (i, j))) - _objective(perturbed(doc, path, -h, (i, j)))) / (2 * h))
                g.append(gr)
            out[path] = g
            continue
        def ll(d):
            return _objective(d) if latent else reference(d, _query_Xnew(d))["log_likelihood"]
        if isinstance(val, list):
            g = []
            for i, v in enumerate(val):
                h = rel_step * max(abs(v), 1e-3)
                g.append((ll(perturbed(doc, path, h, i)) - ll(perturbed(doc, path, -h, i))) / (2 * h))
            out[path] = g
        else:
            h = rel_step * max(abs(val), 1e-3)
            out[path] = (ll(perturbed(doc, path, h)) - ll(perturbed(doc, path, -h))) / (2 * h)
    return out
