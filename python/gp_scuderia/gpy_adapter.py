"""GPy adapter: wire document <-> GPy model, plus reference computation.

GPy is the independent oracle for the numerical fixtures: wire parameters are
GPy-natural (positive, untransformed), so this adapter does no unit conversion.
"""
import contextlib
import functools
import inspect
import numpy as np
import GPy
from ._common import UnsupportedByFramework
from .linear_basis import polynomial_basis, reference as _lb_reference

_KERN = {
    "kern.rbf": GPy.kern.RBF,
    "kern.matern32": GPy.kern.Matern32,
    "kern.matern52": GPy.kern.Matern52,
    "kern.white": GPy.kern.White,
    "kern.bias": GPy.kern.Bias,
    "kern.linear": GPy.kern.Linear,
}
_TAG = {v: k for k, v in _KERN.items()}
# GPy sparse regression selects the approximation by inference method.
_INFER = {"fitc": "FITC", "dtcvar": None}


def _kern_from_wire(node, input_dim):
    t = node["type"]
    if t in ("kern.add", "kern.prod"):
        parts = [_kern_from_wire(p, input_dim) for p in node["parts"]]
        out = parts[0]
        for p in parts[1:]:
            out = out + p if t == "kern.add" else out * p
        return out
    if t == "kern.coregionalize":
        W = np.array(node["W"], float)
        return GPy.kern.Coregionalize(1, output_dim=node["output_dim"], rank=W.shape[1],
                                      W=W, kappa=np.array(node["kappa"], float),
                                      active_dims=node["active_dims"])
    cls = _KERN[t]
    dims = node.get("active_dims")
    if dims is not None:
        input_dim = len(dims)
    kw = {"variances": node["variance"]} if t == "kern.linear" else {"variance": node["variance"]}
    if t in ("kern.rbf", "kern.matern32", "kern.matern52"):
        ls = node["lengthscale"]
        ard = bool(node.get("ARD", isinstance(ls, list)))
        kw.update(lengthscale=ls, ARD=ard)
    if "active_dims" in node:
        kw["active_dims"] = node["active_dims"]
    return cls(input_dim, **kw)


class _FixedStandardize(GPy.util.normalizer.Standardize):
    """GPy Standardize with the wire's mean and std instead of the data's."""

    def __init__(self, mean, std):
        super().__init__()
        self.mean = np.array([[mean]], float)
        self.std = np.array([[std]], float)

    def scale_by(self, Y):
        pass


class _BasisMean(GPy.core.Mapping):
    """Prior mean F(x) beta with fixed beta (mean.linear_basis, beta.mode fixed).

    beta is not a GPy parameter: the wire's fixed mode means it is never estimated.
    """

    def __init__(self, input_dim, powers, beta):
        super().__init__(input_dim=input_dim, output_dim=1, name="basis_mean")
        self.powers = [list(map(int, r)) for r in powers]
        self.beta = np.asarray(beta, float).ravel()
        if len(self.beta) != len(self.powers):
            raise ValueError("beta has %d entries for %d basis columns" % (len(self.beta), len(self.powers)))

    def f(self, X):
        return (polynomial_basis(X, self.powers) @ self.beta)[:, None]

    def update_gradients(self, dL_dF, X):
        pass

    def gradients_X(self, dL_dF, X):
        raise NotImplementedError("gradients with respect to X are not needed for a fixed mean")


def _target_transform(doc):
    """(normalizer, mean_function) kwargs for a GPy model from the wire fields."""
    if "mean" in doc and "normalizer" in doc:
        raise NotImplementedError("mean and normalizer together are not in schema 0.1")
    norm, mf = None, None
    if "normalizer" in doc:
        n = doc["normalizer"]
        if n["type"] == "normalizer.center":
            norm = _FixedStandardize(n["mean"], 1.0)
        elif n["type"] == "normalizer.standardize":
            norm = _FixedStandardize(n["mean"], n["std"])
        else:
            raise NotImplementedError(n["type"])
    if "mean" in doc and doc["mean"]["type"] == "mean.linear_basis":
        node = doc["mean"]
        if node["beta"]["mode"] != "fixed":
            raise UnsupportedByFramework(
                "GPy has no inference for the basis coefficients (beta.mode %s); reference() computes "
                "them from the model's kernel and noise" % node["beta"]["mode"])
        mf = _BasisMean(doc["input_dim"], node["basis"]["powers"], node["beta"]["value"])
    elif "mean" in doc:
        if doc["mean"]["type"] != "mean.constant":
            raise NotImplementedError(doc["mean"]["type"])
        mf = GPy.mappings.Constant(doc["input_dim"], 1, value=doc["mean"]["value"])
    return norm, mf


_NONGAUSS = {"likelihoods.bernoulli": GPy.likelihoods.Bernoulli,
             "likelihoods.poisson": GPy.likelihoods.Poisson}


def _laplace_from_wire(doc, kern, X, Y):
    if doc.get("inference") != "laplace":
        raise UnsupportedByFramework("GPy adapter: inference %s" % doc.get("inference"))
    if doc.get("approximation", "ftc") != "ftc":
        raise NotImplementedError("sparse non-Gaussian models are not defined in 0.1")
    t = doc["likelihood"]["type"]
    if t == "likelihoods.bernoulli" and not np.isin(Y, (0.0, 1.0)).all():
        raise ValueError("likelihoods.bernoulli needs labels in {0, 1}")
    if t == "likelihoods.poisson" and not ((Y >= 0) & (Y == np.round(Y))).all():
        raise ValueError("likelihoods.poisson needs non-negative integer counts")
    return GPy.core.GP(X, Y, kern, _NONGAUSS[t](),
                       inference_method=GPy.inference.latent_function_inference.Laplace())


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


def _golden_convention(fn):
    """Run an entry point under the convention its document records (x-reference.oracle_jitter).

    The process runner (gp_scuderia.run) and the references pass the golden itself, so every benchmark
    and comparison rebuilds the oracle with the jitters that golden was made with. A document without
    the record, such as one whose x-reference has been removed, gets GPy's defaults."""
    @functools.wraps(fn)
    def wrapper(doc, *args, **kwargs):
        with convention((doc.get("x-reference") or {}).get("oracle_jitter")):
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


def _latent_from_wire(doc):
    """models.bayesian_gplvm: GPy.models.BayesianGPLVM with the document's own q(X), Z and parameters."""
    if doc["type"] != "models.bayesian_gplvm":
        raise UnsupportedByFramework("GPy adapter: %s has no adapter path yet" % doc["type"])
    lat = doc["latent"]
    Z = np.array(doc["inducing_inputs"], float)
    kern = _kern_from_wire(doc["kernel"], lat["dim"])
    m = GPy.models.BayesianGPLVM(np.array(doc["data"]["Y"], float), lat["dim"],
                                 X=np.array(lat["mean"], float), X_variance=np.array(lat["variance"], float),
                                 kernel=kern, Z=Z, num_inducing=len(Z))
    m.Gaussian_noise.variance = doc["likelihood"]["variance"]
    # The collapsed bound uses the same 1e-6 Kuu jitter as the sparse regression reference (_vardtc_inference);
    # GPy's minibatch inference defaults to 1e-8, which would put the two 1.7e-3 apart at S -> 0.
    m.inference_method.const_jitter = 1e-6
    # GPy leaves updates switched off after construction, so gradients (not values) are those of
    # the constructor's state until it is switched on; refresh so every gradient is current.
    m.update_model(True)
    return m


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


def from_wire(doc):
    if doc.get("inference") == "vi":
        raise UnsupportedByFramework("GPy adapter: inference vi")
    if "integrate" in doc:
        raise UnsupportedByFramework("GPy adapter: a model with integrate is a posterior over models; use reference()")
    d = doc["input_dim"]
    norm, mf = _target_transform(doc)
    kern = _kern_from_wire(doc["kernel"], d)
    X = np.array(doc["data"]["X"], float)
    Y = np.array(doc["data"]["Y"], float)
    lik = doc["likelihood"]
    approx = doc.get("approximation", "ftc")
    if lik["type"] in _NONGAUSS:
        return _laplace_from_wire(doc, kern, X, Y)
    noise = lik["variance"]
    if lik["type"] == "likelihoods.mixed_gaussian":
        if approx != "ftc":
            raise NotImplementedError("mixed_gaussian with %s" % approx)
        idx = X[:, lik["output_index_column"]].astype(int)[:, None]
        mixed = GPy.likelihoods.MixedNoise([GPy.likelihoods.Gaussian(variance=v) for v in noise])
        return GPy.core.GP(X, Y, kern, mixed, Y_metadata={"output_index": idx},
                           normalizer=norm, mean_function=mf, inference_method=_exact_inference())
    if approx == "ftc":
        m = GPy.models.GPRegression(X, Y, kern, noise_var=noise, normalizer=norm, mean_function=mf)
        m.inference_method = _exact_inference()
        m.parameters_changed()
        return m
    Z = np.array(doc["inducing_inputs"], float)
    if approx == "dtcvar":
        m = GPy.models.SparseGPRegression(X, Y, kern, Z=Z, normalizer=norm, mean_function=mf)
        m.inference_method = _vardtc_inference()
    elif approx == "fitc":
        m = GPy.models.SparseGPRegression(X, Y, kern, Z=Z, normalizer=norm, mean_function=mf)
        m.inference_method = _fitc_inference()
    else:
        raise UnsupportedByFramework("GPy adapter: approximation '%s' has no golden or adapter path yet" % approx)
    m.Gaussian_noise.variance = noise
    m.Z.fix()
    return m


class WireExportError(ValueError):
    """The GPy model cannot be described exactly by the wire format."""


def _kern_to_wire(k, input_dim):
    if isinstance(k, (GPy.kern.Add, GPy.kern.Prod)):
        tag = "kern.add" if isinstance(k, GPy.kern.Add) else "kern.prod"
        return {"type": tag, "parts": [_kern_to_wire(p, input_dim) for p in k.parts]}
    dims = [int(i) for i in k.active_dims]
    if isinstance(k, GPy.kern.Coregionalize):
        return {"type": "kern.coregionalize", "output_dim": int(k.output_dim),
                "W": np.asarray(k.W.values).tolist(),
                "kappa": np.asarray(k.kappa.values).tolist(), "active_dims": dims}
    tag = _TAG.get(type(k))
    if tag is None:
        raise WireExportError("unsupported GPy kernel %s" % type(k).__name__)
    node = {"type": tag, "variance": float((k.variances if tag == "kern.linear" else k.variance)[0])}
    if dims != list(range(input_dim)):
        node["active_dims"] = dims
    if tag in ("kern.rbf", "kern.matern32", "kern.matern52"):
        node["lengthscale"] = [float(v) for v in k.lengthscale] if k.ARD else float(k.lengthscale[0])
        node["ARD"] = bool(k.ARD)
    return node


def _index_column(k):
    """Column carrying the output index: the coregionalize kernel's active dim."""
    cols = set()
    def walk(p):
        if isinstance(p, GPy.kern.Coregionalize):
            cols.add(int(p.active_dims[0]))
        for q in getattr(p, "parts", []):
            walk(q)
    walk(k)
    if len(cols) != 1:
        raise WireExportError("mixed noise needs one coregionalize index column")
    return cols.pop()


def _laplace_to_wire(m, lt):
    if not isinstance(m.inference_method, GPy.inference.latent_function_inference.Laplace):
        raise WireExportError("non-Gaussian likelihood with %s inference; only Laplace is on the wire"
                              % type(m.inference_method).__name__)
    if m.Y.shape[1] != 1:
        raise WireExportError("only one output column is on the wire")
    if getattr(m, "normalizer", None) or getattr(m, "mean_function", None) is not None:
        raise WireExportError("mean and normalizer are not defined for non-Gaussian models in 0.1")
    link = {"likelihoods.bernoulli": "probit", "likelihoods.poisson": "log"}[lt]
    if type(m.likelihood.gp_link).__name__.lower() != link:
        raise WireExportError("unsupported link %s" % type(m.likelihood.gp_link).__name__)
    d = m.input_dim
    return {"schema_version": "0.1", "type": "models.gp", "input_dim": d, "output_dim": 1,
            "approximation": "ftc", "inference": "laplace",
            "kernel": _kern_to_wire(m.kern, d),
            "likelihood": {"type": lt, "link": link},
            "data": {"X": np.asarray(m.X).tolist(), "Y": np.asarray(m.Y).tolist()}}


def to_wire(m):
    """Describe a GPy GPRegression or SparseGPRegression as a wire document.

    Parameters are read from the model. Anything the format cannot carry (a
    normalizer, a mean function, an unsupported kernel or inference method,
    several outputs, a non-Gaussian likelihood) raises WireExportError.
    """
    mixed = isinstance(m.likelihood, GPy.likelihoods.MixedNoise)
    lt = {v: k for k, v in _NONGAUSS.items()}.get(type(m.likelihood))
    if lt is not None:
        return _laplace_to_wire(m, lt)
    if mixed and type(m) is GPy.core.GP:
        pass
    elif not isinstance(m, (GPy.models.GPRegression, GPy.models.SparseGPRegression)):
        raise WireExportError("unsupported GPy model %s" % type(m).__name__)
    norm = getattr(m, "normalizer", None)
    mf = getattr(m, "mean_function", None)
    if norm and mf is not None:
        raise WireExportError("mean and normalizer together are not in schema 0.1")
    if norm and not isinstance(norm, GPy.util.normalizer.Standardize):
        raise WireExportError("unsupported normalizer %s" % type(norm).__name__)
    if mf is not None and not isinstance(mf, (GPy.mappings.Constant, _BasisMean)):
        raise WireExportError("unsupported mean function %s" % type(mf).__name__)
    if not mixed and not isinstance(m.likelihood, GPy.likelihoods.Gaussian):
        raise WireExportError("non-Gaussian likelihood")
    if m.Y.shape[1] != 1:
        raise WireExportError("only one output column is on the wire (stack outputs with an index column)")
    d = m.input_dim
    doc = {"schema_version": "0.1", "input_dim": d, "output_dim": 1}
    if isinstance(m, GPy.models.SparseGPRegression):
        im = m.inference_method
        if isinstance(im, GPy.inference.latent_function_inference.FITC):
            approx = "fitc"
        elif isinstance(im, GPy.inference.latent_function_inference.VarDTC):
            approx = "dtcvar"
        else:
            raise WireExportError("unsupported inference %s" % type(im).__name__)
        doc.update(type="models.sparse_gp_regression", approximation=approx,
                   inducing_inputs=np.asarray(m.Z.values).tolist())
    else:
        doc.update(type="models.gp_regression", approximation="ftc")
    doc["kernel"] = _kern_to_wire(m.kern, d)
    if mixed:
        gl = m.likelihood.likelihoods_list
        col = _index_column(m.kern)
        doc["likelihood"] = {"type": "likelihoods.mixed_gaussian",
                             "variance": [float(g.variance[0]) for g in gl],
                             "output_index_column": col}
    else:
        doc["likelihood"] = {"type": "likelihoods.gaussian",
                             "variance": float(m.likelihood.variance[0])}
    Y = np.asarray(m.Y)  # GPy keeps the original-scale Y; the normalized copy is Y_normalized
    if norm:
        doc["normalizer"] = {"type": "normalizer.standardize",
                             "mean": float(norm.mean.ravel()[0]), "std": float(norm.std.ravel()[0])}
    if mf is not None:
        if isinstance(mf, _BasisMean):
            doc["mean"] = {"type": "mean.linear_basis",
                           "basis": {"type": "basis.polynomial", "powers": [list(r) for r in mf.powers]},
                           "beta": {"mode": "fixed", "value": [float(b) for b in mf.beta]}}
        else:
            doc["mean"] = {"type": "mean.constant", "value": float(np.asarray(mf.C.values).ravel()[0])}
    doc["data"] = {"X": np.asarray(m.X).tolist(), "Y": Y.tolist()}
    return doc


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


@_golden_convention
def reference(doc, Xnew):
    """Compute log-likelihood and predictive mean/variance for doc at Xnew."""
    if "integrate" in doc:
        return _integrate_reference(doc, Xnew)
    Xnew = np.array(Xnew, float)
    if doc.get("mean", {}).get("type") == "mean.linear_basis" and doc["mean"]["beta"]["mode"] != "fixed":
        return _linear_basis_reference(doc, Xnew)
    m = from_wire(doc)
    if doc["likelihood"]["type"] in _NONGAUSS:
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
    noise = float(m.Gaussian_noise.variance)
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
            return _objective(d) if latent else reference(d, doc["x-reference"]["Xnew"])["log_likelihood"]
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
