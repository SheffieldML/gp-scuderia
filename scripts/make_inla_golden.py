#!/usr/bin/env python3
"""Write examples/inla/laplace_bernoulli_inla.yaml (CIP-0007).

The x-reference comes from the independent numpy/scipy quadrature in
check_inla_hyperparameters.py, not from any framework. Run:

    python scripts/make_inla_golden.py
"""
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_inla_hyperparameters as C

root = pathlib.Path(__file__).resolve().parent.parent
X, y = C.make_data()
X = np.round(X, 4)
Xs = np.linspace(-3.5, 3.5, 8)[:, None]
ref = C.reference(X, y, Xs)
assert ref["edge_mass"] < 1e-6, ref["edge_mass"]


def prior(k):
    mu, sigma = C.PRIOR[k]
    return {"type": "prior.log_gaussian", "mu": mu, "sigma": sigma}


def r(v):
    return [round(float(a), 6) for a in np.ravel(v)]


doc = {
    "schema_version": "0.1",
    "type": "models.gp_regression",
    "input_dim": 1,
    "output_dim": 1,
    "approximation": "ftc",
    "inference": "laplace",
    "integrate": {"method": "nested_laplace", "target": ["kernel.lengthscale", "kernel.variance"]},
    "kernel": {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0,
               "priors": {"lengthscale": prior("lengthscale"), "variance": prior("variance")}},
    "likelihood": {"type": "likelihoods.bernoulli", "link": "probit"},
    "data": {"X": X.tolist(), "Y": y.tolist()},
    "x-query": {"Xnew": Xs.tolist()},
    "x-reference": {
        "independent@quadrature": {
            "oracle": {
                "kind": "independent", "method": "quadrature",
                "label": ("scripts/check_inla_hyperparameters.py: dense quadrature over log(theta) of the Laplace "
                          "log marginal likelihood plus the log prior (numpy and scipy only), %d points, "
                          "mass on the box edge %.0e" % (ref["n_points"], ref["edge_mass"])),
                "profile": "independent@quadrature",
            },
            "latent_mean": r(ref["mean"]),
            "latent_var": r(ref["var"]),
            "hyperparameters": {k: {"mean": round(float(m), 6), "sd": round(float(sd), 6)}
                                for k, (m, sd) in ref["hyper"].items()},
            "tolerance": {"latent_mean": 0.05, "latent_var": 0.05, "hyper_mean_in_sd": 0.25},
        },
    },
}
out = root / "examples/inla/laplace_bernoulli_inla.yaml"
out.write_text(yaml.safe_dump(doc, sort_keys=False, default_flow_style=None))
print("wrote", out.relative_to(root))
