"""GPyTorch adapter: wire document -> exact GPyTorch model, plus reference computation.

GPyTorch kernels have no variance of their own, so every leaf is wrapped in a
ScaleKernel (outputscale = wire variance). There is no white kernel (noise lives in
the likelihood), no exact FITC, and no collapsed variational bound, so kern.white,
sparse approximations and coregionalisation raise UnsupportedByFramework rather
than being folded into something that differs numerically.
"""
import numpy as np
import torch
import gpytorch
from ._common import (UnsupportedByFramework, check_single_output_ftc_or,
                      reference_from_transformed, transformed_Y)

torch.set_default_dtype(torch.float64)


def _kern(node, d):
    t = node["type"]
    if t in ("kern.add", "kern.prod"):
        parts = [_kern(p, d) for p in node["parts"]]
        return (gpytorch.kernels.AdditiveKernel if t == "kern.add"
                else gpytorch.kernels.ProductKernel)(*parts)
    if t == "kern.white":
        raise UnsupportedByFramework(
            "GPyTorch has no white kernel; its noise is the likelihood, so kern.white would "
            "change the model if folded into the likelihood variance")
    if t == "kern.coregionalize":
        raise UnsupportedByFramework("kern.coregionalize: GPyTorch multitask models use a Kronecker structure")
    dims = node.get("active_dims")
    kw = {"active_dims": torch.tensor(dims)} if dims is not None else {}
    nd = len(dims) if dims is not None else d
    if t in ("kern.rbf", "kern.matern32", "kern.matern52"):
        ls = node["lengthscale"]
        ard = nd if isinstance(ls, list) else None
        if t == "kern.rbf":
            base = gpytorch.kernels.RBFKernel(ard_num_dims=ard, **kw)
        else:
            base = gpytorch.kernels.MaternKernel(nu=1.5 if t == "kern.matern32" else 2.5,
                                                 ard_num_dims=ard, **kw)
        base.lengthscale = torch.tensor(ls if isinstance(ls, list) else [[float(ls)]]).reshape(1, -1)
        k = gpytorch.kernels.ScaleKernel(base)
        k.outputscale = node["variance"]
        return k
    if t == "kern.bias":
        k = gpytorch.kernels.ConstantKernel(**kw)
        k.constant = torch.tensor(float(node["variance"]))
        return k
    if t == "kern.linear":
        k = gpytorch.kernels.LinearKernel(**kw)
        k.variance = torch.tensor(float(node["variance"]))
        return k
    raise UnsupportedByFramework("GPyTorch adapter: %s" % t)


class _Exact(gpytorch.models.ExactGP):
    def __init__(self, X, y, lik, kern):
        super().__init__(X, y, lik)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kern

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def from_wire(doc):
    if doc.get("inference") is not None:
        raise UnsupportedByFramework("inference %s: this entry point is exact-only%s" % (
            doc["inference"], " (reference handles vi)" if doc["inference"] == "vi" else ""))
    check_single_output_ftc_or(doc, ("ftc",))
    kern = _kern(doc["kernel"], doc["input_dim"])
    X = torch.tensor(np.array(doc["data"]["X"], float))
    y = torch.tensor(transformed_Y(doc).ravel())
    lik = gpytorch.likelihoods.GaussianLikelihood()
    lik.noise = doc["likelihood"]["variance"]
    return _Exact(X, y, lik, kern), lik


class _ExactProbit(gpytorch.likelihoods.BernoulliLikelihood):
    """Probit likelihood with an accurate log Phi. gpytorch.functions.log_normal_cdf is a rational
    approximation that is off by 5e-5 at -2 and 2e-6 at -3, which moves the golden's ELBO by 2e-4
    through the quadrature. torch.special.log_ndtr is exact; the quadrature rule is GPyTorch's own."""

    def expected_log_prob(self, observations, function_dist, *params, **kwargs):
        sign = observations.mul(2).sub(1)
        return self.quadrature(lambda f: torch.special.log_ndtr(f * sign), function_dist)


class _Unwhitened(gpytorch.variational.UnwhitenedVariationalStrategy):
    """GPyTorch's prior p(u) adds a hard-coded 1e-3 to the diagonal of K_uu (jitter ignored), which
    moves the KL by far more than the golden tolerance. Use the strategy's jitter_val instead."""

    @property
    def prior_distribution(self):
        out = self.model.forward(self.inducing_points)
        return gpytorch.distributions.MultivariateNormal(
            out.mean, out.lazy_covariance_matrix.add_jitter(self.jitter_val))


class _Svgp(gpytorch.models.ApproximateGP):
    def __init__(self, Z, kern):
        dist = gpytorch.variational.CholeskyVariationalDistribution(Z.shape[0])
        strat = _Unwhitened(
            self, Z, dist, learn_inducing_locations=False, jitter_val=VI_JITTER)
        super().__init__(strat)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kern

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


VI_JITTER = 1e-10      # the wire format carries no K_uu jitter; match the GPflow reference


def vi_from_wire(doc):
    """Variational GP at the stored q (CIP-0001): non-whitened SVGP with fixed inducing inputs."""
    if doc.get("inference") != "vi":
        raise UnsupportedByFramework("vi_from_wire needs inference: vi")
    if doc.get("approximation") != "dtcvar":
        raise UnsupportedByFramework("vi with approximation %s: only dtcvar (SVGP) is realised" % doc.get("approximation"))
    v = doc["variational"]
    if v["whiten"]:
        raise UnsupportedByFramework("whiten: true depends on how K_uu is factorised and jittered; "
                                     "no convention is stated yet")
    lt = doc["likelihood"]["type"]
    if lt == "likelihoods.gaussian":
        lik = gpytorch.likelihoods.GaussianLikelihood()
        lik.noise = doc["likelihood"]["variance"]
    elif lt == "likelihoods.bernoulli":
        lik = _ExactProbit()
    else:
        raise UnsupportedByFramework("vi with %s" % lt)
    Z = torch.tensor(np.array(doc["inducing_inputs"], float))
    model = _Svgp(Z, _kern(doc["kernel"], doc["input_dim"]))
    dist = model.variational_strategy._variational_distribution
    with torch.no_grad():
        dist.variational_mean.copy_(torch.tensor(v["q_mean"]))
        dist.chol_variational_covar.copy_(torch.tensor(np.array(v["q_chol"], float)))
    model.variational_strategy.variational_params_initialized.fill_(1)
    return model, lik


def vi_reference(doc, Xnew):
    """{elbo, Xnew, mean, var, latent_mean} at the stored q; nothing is optimised."""
    model, lik = vi_from_wire(doc)
    X = torch.tensor(np.array(doc["data"]["X"], float))
    y = torch.tensor(np.array(doc["data"]["Y"], float).ravel())
    Xn = torch.tensor(np.array(Xnew, float))
    n = y.numel()
    model.train(); lik.train()
    with gpytorch.settings.cholesky_jitter(VI_JITTER, VI_JITTER), \
            gpytorch.settings.variational_cholesky_jitter(VI_JITTER, VI_JITTER):
        # num_data = n makes the per-datum value times n the bound with the KL counted once
        elbo = gpytorch.mlls.VariationalELBO(lik, model, num_data=n)(model(X), y).item() * n
        model.eval(); lik.eval()
        with torch.no_grad():
            f = model(Xn)
            if doc["likelihood"]["type"] == "likelihoods.bernoulli":
                p = lik.marginal(f).probs
                mean, var = p, p * (1 - p)
            else:
                py = lik(f)
                mean, var = py.mean, py.variance
    return {"elbo": float(elbo), "Xnew": Xn.numpy().tolist(), "mean": mean.numpy().tolist(),
            "var": var.numpy().tolist(), "latent_mean": f.mean.numpy().tolist()}


def deep_reference(doc, Xnew):
    """models.deep_gp (CIP-0008): each layer is a whitened sparse GP built from GPyTorch kernels.

    The marginals are the collapsed whitened form, mean = A^T m + H W and
    var = diag(K_ff) - diag(A^T A) + diag(A^T S A) with A = L_u^{-1} K_uf and S = L L^T,
    evaluated with K_uu unjittered (the wire format states no jitter). The estimator is
    _common.deep_reference, shared with the other frameworks."""
    from ._common import deep_reference as estimate
    layers = doc["layers"]
    dims = [doc["input_dim"]] + [layer["output_dim"] for layer in layers[:-1]]
    kerns = [_kern(layer["kernel"], d) for layer, d in zip(layers, dims)]

    def tensor(a):
        return torch.tensor(np.array(a, float))

    def marginals(ell, H):
        layer = layers[ell]
        Z, W = tensor(layer["inducing"]["z"]), tensor(layer["mean_map"]["weight"])
        m, Lq = tensor(layer["variational"]["q_mean"]), tensor(layer["variational"]["q_chol"])
        Ht = tensor(H)
        kern = kerns[ell]
        with torch.no_grad():
            Lu = torch.linalg.cholesky(kern(Z).evaluate())
            A = torch.linalg.solve_triangular(Lu, kern(Z, Ht).evaluate(), upper=False)
            mu = A.T @ m + Ht @ W
            var = kern(Ht, diag=True).reshape(-1, 1) - (A * A).sum(0).reshape(-1, 1)
            quad = [((A.T @ (Lq[j] @ Lq[j].T)) * A.T).sum(1) for j in range(Lq.shape[0])]
            var = var + torch.stack(quad, 1)
        return mu.numpy(), var.numpy()

    def kl(ell):
        layer = layers[ell]
        m, Lq = tensor(layer["variational"]["q_mean"]), tensor(layer["variational"]["q_chol"])
        M = m.shape[0]
        prior = torch.distributions.MultivariateNormal(torch.zeros(M), torch.eye(M))
        return float(sum(torch.distributions.kl_divergence(
            torch.distributions.MultivariateNormal(m[:, j], scale_tril=Lq[j]), prior)
            for j in range(Lq.shape[0])))

    return estimate(doc, Xnew, marginals, kl)


def reference(doc, Xnew):
    if doc.get("type") == "models.deep_gp":
        return deep_reference(doc, Xnew)
    if doc.get("inference") == "vi":
        return vi_reference(doc, Xnew)
    model, lik = from_wire(doc)
    Xn = np.array(Xnew, float)
    model.train(); lik.train()
    # max_cholesky_size: above 800 points GPyTorch switches to conjugate gradients and stochastic
    # log-determinants, which is an approximation; a conformance reference must be the exact value.
    with gpytorch.settings.cholesky_jitter(1e-12, 1e-12), gpytorch.settings.max_cholesky_size(10 ** 9):
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, model)
        ll = mll(model(*model.train_inputs), model.train_targets).item() * len(model.train_targets)
        model.eval(); lik.eval()
        with torch.no_grad():
            pred = lik(model(torch.tensor(Xn)))
    return reference_from_transformed(doc, ll, pred.mean.numpy(), pred.variance.numpy(), Xn)


def _modules(k, node, path, out):
    """wire path -> (module, property name) for each differentiable parameter."""
    if "parts" in node:
        for i, (kp, n) in enumerate(zip(k.kernels, node["parts"])):
            _modules(kp, n, "%s.parts.%d" % (path, i), out)
        return
    t = node["type"]
    if t in ("kern.rbf", "kern.matern32", "kern.matern52"):
        out[path + ".variance"] = (k, "outputscale")
        out[path + ".lengthscale"] = (k.base_kernel, "lengthscale")
    elif t == "kern.bias":
        out[path + ".variance"] = (k, "constant")
    elif t == "kern.linear":
        out[path + ".variance"] = (k, "variance")


def gradient(doc):
    """dLL/d(wire parameter): autograd to the raw (unconstrained) parameter, then divide by
    d(natural value)/d(raw), taken from GPyTorch's own constraint (elementwise)."""
    from .params import wire_paths
    wire_paths(doc)
    model, lik = from_wire(doc)
    mods = {}
    _modules(model.covar_module, doc["kernel"], "kernel", mods)
    mods["likelihood.variance"] = (lik, "noise")
    model.train(); lik.train()
    with gpytorch.settings.cholesky_jitter(1e-12, 1e-12), gpytorch.settings.max_cholesky_size(10 ** 9):
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, model)
        ll = mll(model(*model.train_inputs), model.train_targets) * len(model.train_targets)
    out = {}
    for path, (mod, prop) in mods.items():
        raw = getattr(mod, "raw_" + prop)
        dll = torch.autograd.grad(ll, raw, retain_graph=True)[0]
        dnat = torch.autograd.grad(getattr(mod, prop).sum(), raw)[0]
        g = (dll / dnat).detach().numpy().ravel()
        out[path] = g.tolist() if g.size > 1 else float(g[0])
    return out
