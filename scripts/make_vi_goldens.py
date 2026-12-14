#!/usr/bin/env python3
"""Generate the variational-inference goldens in examples/vi/ (CIP-0001).

Oracle: GPflow SVGP, run from the pinned environment (ci/pinned-gpflow.txt).
    .venv-gpflow/bin/python scripts/make_vi_goldens.py

vi_gaussian_z_equals_x  Gaussian likelihood, Z = X, q at its optimum. The ELBO
    then equals the exact log marginal likelihood, so the golden cross-checks
    the uncollapsed (vi) and collapsed (dtcvar) code paths. The script asserts
    that against an independent numpy computation and against SGPR.
vi_bernoulli  Probit likelihood, four inducing points, q after optimisation.
    The ELBO depends on the stored q, so it is a deterministic check at q.

Both use whiten: false, so the stored q does not depend on how a framework
factorises (and jitters) K_uu. A whitened golden needs that convention stated
first.
"""
import pathlib
import sys
import numpy as np
import yaml
import tensorflow as tf
import gpflow
from scipy.optimize import minimize
from scipy.stats import norm

root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "python"))
from gp_scuderia import to_json_twin
out = root / "examples/vi"
out.mkdir(exist_ok=True)
gpflow.config.set_default_jitter(1e-10)   # the wire format carries no jitter

VAR, LS = 1.3, 0.7


def rbf(A, B):
    return VAR * np.exp(-0.5 * (A - B.T) ** 2 / LS ** 2)


def dump(name, doc):
    class D(yaml.SafeDumper):
        pass
    D.add_representer(float, lambda d, v: d.represent_scalar("tag:yaml.org,2002:float", repr(float(v))))
    D.add_representer(list, lambda d, v: d.represent_sequence("tag:yaml.org,2002:seq", v,
                      flow_style=all(not isinstance(x, (list, dict)) for x in v)))
    (out / name).write_text(yaml.dump(doc, Dumper=D, sort_keys=False))
    to_json_twin(out / name)


def kern():
    return gpflow.kernels.SquaredExponential(variance=VAR, lengthscales=LS)


def head(approx, X, Y, Z, lik, v):
    return {
        "schema_version": "0.1", "type": "models.gp", "input_dim": 1, "output_dim": 1,
        "approximation": approx, "inference": "vi",
        "inducing_inputs": Z.tolist(),
        "kernel": {"type": "kern.rbf", "variance": VAR, "lengthscale": LS, "ARD": False},
        "likelihood": lik,
        "variational": {"family": "variational.gaussian", "whiten": False,
                        "q_mean": v["m"].tolist(), "q_chol": v["L"].tolist()},
        "data": {"X": X.tolist(), "Y": Y.tolist()},
    }


# --- Gaussian, Z = X ---------------------------------------------------------
rng = np.random.RandomState(3)
n, noise = 8, 0.1
X = np.sort(rng.uniform(-2, 2, (n, 1)), axis=0)
Y = np.sin(2 * X) + 0.3 * rng.randn(n, 1)
K = rbf(X, X)
A = K + noise * np.eye(n)
m_opt = K @ np.linalg.solve(A, Y)[:, 0]
S_opt = K - K @ np.linalg.solve(A, K)
S_opt = 0.5 * (S_opt + S_opt.T)
L_opt = np.linalg.cholesky(S_opt + 1e-12 * np.eye(n))
exact = -0.5 * (Y.T @ np.linalg.solve(A, Y))[0, 0] - 0.5 * np.linalg.slogdet(A)[1] - 0.5 * n * np.log(2 * np.pi)

svgp = gpflow.models.SVGP(kern(), gpflow.likelihoods.Gaussian(noise), gpflow.inducing_variables.InducingPoints(X),
                          whiten=False, q_mu=m_opt[:, None], q_sqrt=L_opt[None])
data = (tf.constant(X), tf.constant(Y))
elbo = float(svgp.elbo(data))
sgpr = float(gpflow.models.SGPR(data, kern(), X, noise_variance=noise).elbo())
assert abs(elbo - exact) < 1e-6 and abs(sgpr - exact) < 1e-6, (elbo, sgpr, exact)

Xnew = np.array([[-1.5], [0.2], [2.5]])
mu, var = svgp.predict_y(tf.constant(Xnew))
doc = head("dtcvar", X, Y, X, {"type": "likelihoods.gaussian", "variance": noise}, {"m": m_opt, "L": L_opt})
doc["x-query"] = {"Xnew": Xnew.tolist()}
doc["x-reference"] = {"gpflow@2.11.2": {
    "elbo": elbo, "mean": mu.numpy()[:, 0].tolist(), "var": var.numpy()[:, 0].tolist(),
    "oracle": {"kind": "library", "framework": "gpflow", "version": "2.11.2",
               "label": "GPflow SVGP", "profile": "gpflow@2.11.2"},
    "tolerance": {"elbo": 1e-6, "mean": 1e-6, "var": 1e-6},
    "x-note": "Z = X and q is optimal, so elbo equals the exact log marginal likelihood (asserted at generation).",
}}
dump("vi_gaussian_z_equals_x.yaml", doc)
print("gaussian: elbo %.10f exact %.10f sgpr %.10f" % (elbo, exact, sgpr))

# --- Bernoulli (probit), m < n ----------------------------------------------
n, m = 12, 4
X = np.sort(rng.uniform(-3, 3, (n, 1)), axis=0)
Y = (rng.uniform(size=(n, 1)) < norm.cdf(1.5 * np.sin(X))).astype(float)
Z = np.linspace(-2.5, 2.5, m)[:, None]
# GPflow's default probit inverse link is (1 - 2e-3) Phi(f) + 1e-3, which is not the wire format's Phi(f).
probit = lambda f: 0.5 * (1.0 + tf.math.erf(f / np.sqrt(2.0)))
svgp = gpflow.models.SVGP(kern(), gpflow.likelihoods.Bernoulli(invlink=probit), gpflow.inducing_variables.InducingPoints(Z),
                          whiten=False)
gpflow.set_trainable(svgp.kernel, False)
gpflow.set_trainable(svgp.inducing_variable, False)
data = (tf.constant(X), tf.constant(Y))
res = gpflow.optimizers.Scipy().minimize(svgp.training_loss_closure(data), svgp.trainable_variables,
                                         options={"maxiter": 200})
elbo = float(svgp.elbo(data))
q_mu, q_sqrt = svgp.q_mu.numpy()[:, 0], np.tril(svgp.q_sqrt.numpy()[0])

# Independent ELBO: 100-point Gauss-Hermite over the marginals plus the KL, in numpy.
Kzz, Kzx, kxx = rbf(Z, Z) + 1e-10 * np.eye(m), rbf(Z, X), np.full(n, VAR)
Ai = np.linalg.solve(Kzz, Kzx)
S = q_sqrt @ q_sqrt.T
fm = Ai.T @ q_mu
fv = kxx - np.sum(Kzx * Ai, 0) + np.sum(Ai * (S @ Ai), 0)
t, w = np.polynomial.hermite.hermgauss(100)
f = fm[:, None] + np.sqrt(2 * fv)[:, None] * t[None]
ye = np.where(Y[:, 0] > 0.5, 1.0, 0.0)[:, None]
ell = np.sum((np.log(norm.cdf(f * (2 * ye - 1))) * w[None]).sum(1) / np.sqrt(np.pi))
kl = 0.5 * (np.trace(np.linalg.solve(Kzz, S)) + q_mu @ np.linalg.solve(Kzz, q_mu) - m
            + np.linalg.slogdet(Kzz)[1] - np.linalg.slogdet(S)[1])
assert abs(elbo - (ell - kl)) < 1e-6, (elbo, ell - kl)

Xnew = np.array([[-2.0], [0.0], [1.7]])
mu, var = svgp.predict_y(tf.constant(Xnew))
fmu, fvar = svgp.predict_f(tf.constant(Xnew))
doc = head("dtcvar", X, Y, Z, {"type": "likelihoods.bernoulli", "link": "probit"}, {"m": q_mu, "L": q_sqrt})
doc["x-query"] = {"Xnew": Xnew.tolist()}
doc["x-reference"] = {"gpflow@2.11.2": {
    "elbo": elbo, "mean": mu.numpy()[:, 0].tolist(), "var": var.numpy()[:, 0].tolist(),
    "latent_mean": fmu.numpy()[:, 0].tolist(),
    "oracle": {"kind": "library", "framework": "gpflow", "version": "2.11.2",
               "label": "GPflow SVGP", "profile": "gpflow@2.11.2"},
    "tolerance": {"elbo": 1e-6, "mean": 1e-6, "var": 1e-6, "latent_mean": 1e-6},
    "x-quadrature": "gauss-hermite-100 in the independent check; GPflow uses its own quadrature",
    "x-gpflow-quirk": "GPflow's default probit link is (1 - 2e-3) Phi(f) + 1e-3, 2e-3 off the wire format; this golden uses exact Phi.",
    "x-note": "q is the optimum for these hyperparameters, stored as given; the ELBO is a deterministic check at q.",
}}
dump("vi_bernoulli.yaml", doc)
print("bernoulli: elbo %.10f numpy %.10f" % (elbo, ell - kl))
