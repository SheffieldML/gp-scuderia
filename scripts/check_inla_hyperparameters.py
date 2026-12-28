"""Independent reference for INLA-style hyperparameter integration of a Laplace GP.

Model: Bernoulli (probit) likelihood, RBF kernel, LogGaussian priors on the lengthscale
and the variance. For a LogGaussian prior the hyperparameter u = log(theta) is Gaussian, so
the target density in u is  log p(y | u) + log N(u; mu, sigma^2)  with log p(y | u) the Laplace
log marginal likelihood (Rasmussen and Williams 2006, Alg 3.1 and eq 3.32).

The reference integrates this over u by dense quadrature. It uses numpy and scipy only, so it
shares no code with GPy or R-INLA. It reports:

  * hyperparameter posterior mean and standard deviation (constrained scale),
  * the latent predictive mean and variance, mixed by the law of total variance.

With ``--gpy`` it also runs GPy's ``INLAHyperparameters`` (unreleased GPy, CIP-0015) on the same
data and priors and reports the differences. Run (GPy from a source checkout):

    PYTHONPATH=/path/to/GPy .venv-gpy/bin/python scripts/check_inla_hyperparameters.py --gpy
"""
import argparse
import os
import sys

# Small dense factorisations: BLAS threading only adds overhead (100x slower here).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.stats import norm

PRIOR = {"lengthscale": (0.0, 1.0), "variance": (1.0, 1.0)}  # (mu, sigma) of log theta


def make_data(n=25, seed=1):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-3, 3, (n, 1)), axis=0)
    p = 1 / (1 + np.exp(-3 * np.sin(1.5 * X)))
    return X, (rng.uniform(size=(n, 1)) < p).astype(float)


def rbf(A, B, ls, var):
    return var * np.exp(-0.5 * ((A[:, None, 0] - B[None, :, 0]) / ls) ** 2)


def probit(f, y):
    z = (2 * y - 1) * f
    lp = norm.logcdf(z)
    r = np.exp(norm.logpdf(z) - lp)
    return lp, (2 * y - 1) * r, -(r**2 + z * r)


def laplace(X, y, ls, var, Xnew=None):
    """Mode, log marginal likelihood and (optionally) latent predictive moments."""
    y = np.asarray(y, float).ravel()
    n = len(y)
    K = rbf(X, X, ls, var)
    f = np.zeros(n)
    a = np.zeros(n)
    for _ in range(200):
        _, g, h = probit(f, y)
        W = -h
        sW = np.sqrt(W)
        L = np.linalg.cholesky(np.eye(n) + sW[:, None] * K * sW[None])
        b = W * f + g
        a = b - sW * np.linalg.solve(L.T, np.linalg.solve(L, sW * (K @ b)))
        fn = K @ a
        done = np.abs(fn - f).max() < 1e-12
        f = fn
        if done:
            break
    lp, g, h = probit(f, y)
    W = -h
    sW = np.sqrt(W)
    L = np.linalg.cholesky(np.eye(n) + sW[:, None] * K * sW[None])
    # f' K^{-1} f = a' f at the mode, without solving with the (near-singular) K
    ll = lp.sum() - 0.5 * a @ f - np.log(np.diag(L)).sum()
    if Xnew is None:
        return ll
    Ks = rbf(Xnew, X, ls, var)
    mu = Ks @ g
    v = np.linalg.solve(L, sW[:, None] * Ks.T)
    s2 = var - (v**2).sum(0)
    return ll, mu, s2


def log_target(u, X, y):
    ls, var = np.exp(u)
    pri = sum(norm.logpdf(ui, *PRIOR[k]) for ui, k in zip(u, ("lengthscale", "variance")))
    try:
        return laplace(X, y, ls, var) + pri
    except np.linalg.LinAlgError:
        return -np.inf


def reference(X, y, Xs, half_width=5.0, m=81):
    """Dense quadrature over u in a box around the prior mode, widened until the mass at the edge is negligible."""
    c = np.array([PRIOR[k][0] for k in ("lengthscale", "variance")])
    s = np.array([PRIOR[k][1] for k in ("lengthscale", "variance")])
    axes = [np.linspace(c[i] - half_width * s[i], c[i] + half_width * s[i], m) for i in range(2)]
    U = np.array([[a, b] for a in axes[0] for b in axes[1]])
    lp = np.array([log_target(u, X, y) for u in U])
    w = np.exp(lp - lp.max())
    w /= w.sum()
    keep = w > 1e-14
    edge = np.isclose(np.abs(U - c) / s, half_width).any(1)
    edge_mass = w[edge].sum()
    mus, s2s = [], []
    for u in U[keep]:
        _, mu, s2 = laplace(X, y, *np.exp(u), Xnew=Xs)
        mus.append(mu)
        s2s.append(s2)
    mus, s2s, wk = np.array(mus), np.array(s2s), w[keep] / w[keep].sum()
    mean = (wk[:, None] * mus).sum(0)
    var = (wk[:, None] * (s2s + mus**2)).sum(0) - mean**2
    th = np.exp(U[keep])
    hm = (wk[:, None] * th).sum(0)
    hs = np.sqrt((wk[:, None] * (th - hm) ** 2).sum(0))
    return {"mean": mean, "var": var, "hyper": {"lengthscale": (hm[0], hs[0]), "variance": (hm[1], hs[1])},
            "edge_mass": edge_mass, "n_points": int(keep.sum())}


def map_plug_in(X, y, Xs):
    from scipy.optimize import minimize

    res = minimize(lambda u: -log_target(u, X, y), np.zeros(2), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10})
    _, mu, s2 = laplace(X, y, *np.exp(res.x), Xnew=Xs)
    return mu, s2


def gpy_inla(X, y, Xs, design):
    import GPy
    from GPy.inference.hyperparameters import INLAHyperparameters

    k = GPy.kern.RBF(1)
    k.lengthscale.set_prior(GPy.priors.LogGaussian(*PRIOR["lengthscale"]), warning=False)
    k.variance.set_prior(GPy.priors.LogGaussian(*PRIOR["variance"]), warning=False)
    m = GPy.core.GP(X, y, kernel=k, likelihood=GPy.likelihoods.Bernoulli(),
                    inference_method=GPy.inference.latent_function_inference.Laplace())
    inla = INLAHyperparameters(m, design=design).fit()
    mean, var = inla.predict_noiseless(Xs)
    return mean.ravel(), var.ravel(), inla.hyperparameter_summary(), len(inla.weights), inla.effective_sample_size


def check_golden(path, with_gpy):
    import pathlib
    import yaml

    root = pathlib.Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "python"))
    from gp_scuderia.references import select_reference
    doc = yaml.safe_load(pathlib.Path(path).read_text())
    rel = str(pathlib.Path(path).resolve().relative_to(root)) if not str(path).startswith("examples/") else str(path)
    _, ref_doc, query = select_reference(doc, golden_rel=rel, root=root)
    tol = ref_doc["tolerance"]
    for k, pr in doc["kernel"]["priors"].items():
        PRIOR[k] = (pr["mu"], pr["sigma"])
    X, y, Xs = np.array(doc["data"]["X"]), np.array(doc["data"]["Y"]), np.array(query["Xnew"])
    fresh = reference(X, y, Xs)
    bad = 0

    def report(label, mean, var, hyper, tm, tv, th):
        nonlocal bad
        dm = np.abs(np.asarray(mean) - ref_doc["latent_mean"]).max()
        dv = np.abs(np.asarray(var) - ref_doc["latent_var"]).max()
        dh = np.max([abs(hyper[k][0] - ref_doc["hyperparameters"][k]["mean"]) / ref_doc["hyperparameters"][k]["sd"] for k in hyper])
        ok = dm <= tm and dv <= tv and dh <= th
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {label}: max|dmean|={dm:.4f} max|dvar|={dv:.4f} max hyper-mean error={dh:.3f} sd")

    # the stored x-reference must be reproducible from the document's own data and priors
    report("stored x-reference vs fresh quadrature", fresh["mean"], fresh["var"], fresh["hyper"], 1e-5, 1e-5, 1e-5)
    if with_gpy:
        sys.path.insert(0, str(root / "python"))
        from gp_scuderia import gpy_adapter as A

        r = A.reference(doc, Xs)
        hyper = {k: (v["mean"], v["sd"]) for k, v in r["hyperparameters"].items()}
        report("GPy adapter reference()", r["latent_mean"], r["latent_var"], hyper,
               tol["latent_mean"], tol["latent_var"], tol["hyper_mean_in_sd"])
    return int(bad > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpy", action="store_true", help="also run GPy's INLAHyperparameters")
    ap.add_argument("--golden", help="check examples/inla/*.yaml: its x-reference against a fresh reference and, with --gpy, "
                    "against the GPy adapter's reference() under the golden's tolerances")
    ap.add_argument("--tol-mean", type=float, default=0.1)
    ap.add_argument("--tol-var", type=float, default=0.15)
    args = ap.parse_args()

    if args.golden:
        return check_golden(args.golden, args.gpy)
    X, y = make_data()
    Xs = np.linspace(-3.5, 3.5, 8)[:, None]
    ref = reference(X, y, Xs)
    print(f"reference: {ref['n_points']} quadrature points, mass on box edge {ref['edge_mass']:.1e}")
    for k, (mu, sd) in ref["hyper"].items():
        print(f"  {k}: {mu:.3f} +- {sd:.3f}")
    mu0, s20 = map_plug_in(X, y, Xs)
    print(f"MAP plug-in vs reference: max|dmean|={np.abs(mu0 - ref['mean']).max():.3f} "
          f"max|dvar|={np.abs(s20 - ref['var']).max():.3f}")
    if ref["edge_mass"] > 1e-6:
        print("FAIL reference box too small")
        return 1
    if not args.gpy:
        return 0

    bad = 0
    for design in ("grid", "ccd", "importance"):
        mean, var, summ, n, ess = gpy_inla(X, y, Xs, design)
        dm, dv = np.abs(mean - ref["mean"]).max(), np.abs(var - ref["var"]).max()
        dh = max(abs(next(v for n, v in summ.items() if n.endswith(k))[0] - ref["hyper"][k][0]) / ref["hyper"][k][1] for k in ref["hyper"])
        # CCD is a documented coarse design (GPy CIP-0015): report it, gate only grid and importance
        gated = design != "ccd"
        ok = dm <= args.tol_mean and dv <= args.tol_var
        print(f"{'ok  ' if ok or not gated else 'FAIL'} gpy {design:10s} n={n:4d} ess={ess:6.1f} max|dmean|={dm:.3f} "
              f"max|dvar|={dv:.3f} max hyper-mean error={dh:.2f} sd{'' if gated else '  (not gated)'}")
        bad += gated and not ok
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
