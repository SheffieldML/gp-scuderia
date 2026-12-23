#!/usr/bin/env python3
"""Check a framework's vi adapter (gpflow, gpytorch or gpjax) against the examples/vi goldens (CIP-0001).

1. vi_reference reproduces each golden's elbo and predictive moments within its tolerances.
2. An independent numpy ELBO, computed from the wire document alone (closed-form expected
   log-likelihood for Gaussian, 100-point Gauss-Hermite for probit, plus the KL), agrees with
   the golden. Only the RBF kernel is implemented here.
3. For the Gaussian Z = X golden the ELBO equals the exact log marginal likelihood.
4. What the adapter cannot realise is refused, not substituted: whiten: true, approximation ftc,
   and an inference-tagged document passed to the exact path.
Usage: .venv-<fw>/bin/python scripts/check_vi.py gpflow|gpytorch|gpjax
Needs that framework's pinned environment (ci/pinned-<fw>.txt).
"""
import copy, pathlib, sys
import numpy as np, yaml
from scipy.stats import norm

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
import importlib
A = importlib.import_module("gp_scuderia.%s_adapter" % sys.argv[1])
from gp_scuderia._common import UnsupportedByFramework

bad = 0


def check(label, ok):
    global bad
    print(("ok   " if ok else "FAIL ") + label)
    bad += not ok


def numpy_elbo(doc):
    k = doc["kernel"]
    assert k["type"] == "kern.rbf"
    rbf = lambda a, b: k["variance"] * np.exp(-0.5 * (a - b.T) ** 2 / k["lengthscale"] ** 2)
    X, Y = np.array(doc["data"]["X"]), np.array(doc["data"]["Y"])[:, 0]
    Z = np.array(doc["inducing_inputs"])
    m, n = len(Z), len(X)
    q_mu, S = np.array(doc["variational"]["q_mean"]), None
    L = np.array(doc["variational"]["q_chol"])
    S = L @ L.T
    Kzz, Kzx = rbf(Z, Z) + 1e-10 * np.eye(m), rbf(Z, X)
    Ai = np.linalg.solve(Kzz, Kzx)
    fm = Ai.T @ q_mu
    fv = np.full(n, k["variance"]) - np.sum(Kzx * Ai, 0) + np.sum(Ai * (S @ Ai), 0)
    lik = doc["likelihood"]
    if lik["type"] == "likelihoods.gaussian":
        s2 = lik["variance"]
        ell = np.sum(-0.5 * np.log(2 * np.pi * s2) - 0.5 * ((Y - fm) ** 2 + fv) / s2)
    else:
        t, w = np.polynomial.hermite.hermgauss(100)
        f = fm[:, None] + np.sqrt(2 * fv)[:, None] * t[None]
        sign = (2 * Y - 1)[:, None]
        ell = np.sum((np.log(norm.cdf(f * sign)) * w[None]).sum(1) / np.sqrt(np.pi))
    kl = 0.5 * (np.trace(np.linalg.solve(Kzz, S)) + q_mu @ np.linalg.solve(Kzz, q_mu) - m
                + np.linalg.slogdet(Kzz)[1] - np.linalg.slogdet(S)[1])
    return ell - kl


from gp_scuderia.references import select_reference
for path in sorted((root / "examples/vi").glob("*.yaml")):
    doc = yaml.safe_load(path.read_text())
    rel = str(path.relative_to(root))
    _, ref, query = select_reference(doc, golden_rel=rel, root=root)
    got = A.vi_reference(doc, query["Xnew"])
    for key, tol in ref["tolerance"].items():
        d = np.max(np.abs(np.asarray(got[key]) - np.asarray(ref[key])))
        check("%s: adapter %s within %g (dev %.2e)" % (path.stem, key, tol, d), d <= tol)
    ind = numpy_elbo(doc)
    check("%s: independent numpy elbo %.9f vs golden %.9f" % (path.stem, ind, ref["elbo"]),
          abs(ind - ref["elbo"]) < ref["tolerance"]["elbo"])
    if path.stem == "vi_gaussian_z_equals_x":
        X, Y = np.array(doc["data"]["X"]), np.array(doc["data"]["Y"])
        k = doc["kernel"]
        K = k["variance"] * np.exp(-0.5 * (X - X.T) ** 2 / k["lengthscale"] ** 2)
        Ac = K + doc["likelihood"]["variance"] * np.eye(len(X))
        exact = -0.5 * (Y.T @ np.linalg.solve(Ac, Y))[0, 0] - 0.5 * np.linalg.slogdet(Ac)[1] \
            - 0.5 * len(X) * np.log(2 * np.pi)
        check("%s: elbo equals the exact log marginal likelihood (%.2e)" % (path.stem, abs(ref["elbo"] - exact)),
              abs(ref["elbo"] - exact) < 1e-6)

doc = yaml.safe_load((root / "examples/vi/vi_gaussian_z_equals_x.yaml").read_text())


def refused(d, fn):
    try:
        fn(d)
    except UnsupportedByFramework:
        return True
    return False


w = copy.deepcopy(doc); w["variational"]["whiten"] = True
check("whiten: true is refused", refused(w, lambda d: A.vi_reference(d, [[0.0]])))
f = copy.deepcopy(doc); f["approximation"] = "ftc"
check("vi with ftc is refused", refused(f, lambda d: A.vi_reference(d, [[0.0]])))
check("the exact path refuses an inference-tagged document", refused(doc, A.from_wire))
sys.exit(1 if bad else 0)
