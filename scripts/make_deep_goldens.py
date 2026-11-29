#!/usr/bin/env python3
"""Generate the deep GP goldens in examples/deep/ (CIP-0008, step 4).

Oracle: GPy, through the collapsed dtcvar golden examples/dtcvar_ard_data.yaml.
    .venv-gpy/bin/python scripts/make_deep_goldens.py

deep_one_layer  One deep layer is one sparse GP with whitened q(u). Its q is set to the optimum
    for the example's hyperparameters, so the ELBO equals the collapsed dtcvar bound and the
    predictive equals the collapsed predictive. This is check 1 of CIP-0008 (deterministic, no
    Monte Carlo) and the gate for declaring models: [deep_gp].

The x-reference values are GPy's. The script recomputes the optimal whitened q, the ELBO and the
predictive in numpy, and asserts agreement with GPy at generation, so a wrong q or a wrong
whitening convention fails here rather than in a framework adapter.
"""
import pathlib
import sys

import numpy as np
import yaml

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
from gp_scuderia import dump, to_json_twin

out = root / "examples/deep"
out.mkdir(exist_ok=True)
src = yaml.safe_load((root / "examples/dtcvar_ard_data.yaml").read_text())

# --- The collapsed sparse GP that the one-layer deep GP must reproduce -----
kern = src["kernel"]
assert kern["type"] == "kern.add" and [p["type"] for p in kern["parts"]] == ["kern.rbf", "kern.bias"]
rbf, bias = kern["parts"]
ls = np.asarray(rbf["lengthscale"], dtype=float)
var_rbf, var_bias = float(rbf["variance"]), float(bias["variance"])
sig2 = float(src["likelihood"]["variance"])

X = np.asarray(src["data"]["X"], dtype=float)
y = np.asarray(src["data"]["Y"], dtype=float)
Z = np.asarray(src["inducing_inputs"], dtype=float)
Xs = np.asarray(src["x-reference"]["Xnew"], dtype=float)
N, M = X.shape[0], Z.shape[0]


def k(A, B):
    d = (A[:, None, :] - B[None, :, :]) / ls
    return var_rbf * np.exp(-0.5 * np.sum(d * d, -1)) + var_bias


kdiag = var_rbf + var_bias

# Collapsed (Titsias) bound, as GPy's dtcvar computes it.
Kuu, Kuf = k(Z, Z), k(Z, X)
Qff = Kuf.T @ np.linalg.solve(Kuu, Kuf)
C = Qff + sig2 * np.eye(N)
collapsed = (-0.5 * N * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(C)[1]
             - 0.5 * y[:, 0] @ np.linalg.solve(C, y[:, 0])
             - 0.5 / sig2 * (N * kdiag - np.trace(Qff)))
gpy_bound = float(src["x-reference"]["log_likelihood"])
assert abs(collapsed - gpy_bound) < 1e-6, (collapsed, gpy_bound)

# --- Optimal whitened q(v), u = Lu v with Kuu = Lu Lu^T -------------------
Lu = np.linalg.cholesky(Kuu)
A = np.linalg.solve(Lu, Kuf)              # M x N; f = A^T v
beta = 1.0 / sig2
Sv = np.linalg.inv(np.eye(M) + beta * A @ A.T)
mv = beta * Sv @ A @ y[:, 0]
Lv = np.linalg.cholesky(Sv)

# The whitened ELBO at (mv, Sv): E_q[log N(y | f, sig2)] - KL(q(v) || N(0, I)).
fm = A.T @ mv
fv = kdiag - np.sum(A * A, 0) + np.einsum("in,ij,jn->n", A, Sv, A)
ell = -0.5 * N * np.log(2 * np.pi * sig2) - 0.5 / sig2 * (np.sum((y[:, 0] - fm) ** 2) + np.sum(fv))
kl = 0.5 * (np.trace(Sv) + mv @ mv - M - np.linalg.slogdet(Sv)[1])
elbo = ell - kl
assert abs(elbo - collapsed) < 1e-8, (elbo, collapsed)

# Predictive y at the stated inputs (GPy's predict includes the likelihood noise).
As = np.linalg.solve(Lu, k(Z, Xs))
fs_mean = As.T @ mv
fs_var = kdiag - np.sum(As * As, 0) + np.einsum("in,ij,jn->n", As, Sv, As)
ys_mean, ys_var = fs_mean, fs_var + sig2
assert np.max(np.abs(ys_mean - np.asarray(src["x-reference"]["mean"]))) < 1e-7
assert np.max(np.abs(ys_var - np.asarray(src["x-reference"]["var"]))) < 1e-5

# --- The deep document -----------------------------------------------------
doc = {
    "schema_version": "0.1",
    "type": "models.deep_gp",
    "input_dim": 2,
    "output_dim": 1,
    "inference": "vi",
    "layers": [{
        "kernel": kern,
        "inducing": {"family": "points", "z": Z.tolist()},
        "mean_map": {"type": "mean.linear", "weight": np.zeros((2, 1)).tolist()},
        "variational": {"family": "variational.gaussian", "whiten": True,
                        "q_mean": mv[:, None].tolist(), "q_chol": [Lv.tolist()]},
        "output_dim": 1,
    }],
    "likelihood": {"type": "likelihoods.gaussian", "variance": sig2},
    "monte_carlo": {"num_samples": 1, "seed": 0},
    "data": {"X": X.tolist(), "Y": y.tolist()},
    "x-reference": {
        "elbo": gpy_bound,
        "Xnew": Xs.tolist(),
        "mean": src["x-reference"]["mean"],
        "var": src["x-reference"]["var"],
        "oracle": "GPy collapsed dtcvar (examples/dtcvar_ard_data.yaml)",
        "tolerance": {"elbo": 1e-4, "mean": 1e-7, "var": 1e-5},
        "x-note": "One layer, so there is no Monte Carlo term. q is the optimum of the whitened bound for these "
                  "hyperparameters, so the ELBO and predictive equal the collapsed sparse GP (asserted at generation).",
    },
}
path = out / "deep_one_layer.yaml"
dump(doc, path)
to_json_twin(path)
print("deep_one_layer: elbo %.10f collapsed %.10f gpy %.10f" % (elbo, collapsed, gpy_bound))
