#!/usr/bin/env python3
"""Generate the deep GP goldens in examples/deep/ (CIP-0008, step 4).

Oracle: GPy, through the collapsed dtcvar golden examples/dtcvar_ard_data.yaml.
    .venv-gpy/bin/python scripts/make_deep_goldens.py

deep_one_layer  One deep layer is one sparse GP with whitened q(u). Its q is set to the optimum
    for the example's hyperparameters, so the ELBO equals the collapsed dtcvar bound and the
    predictive equals the collapsed predictive. This is check 1 of CIP-0008 (deterministic, no
    Monte Carlo) and the gate for declaring models: [deep_gp].

deep_two_layer  Two layers with frozen hidden-layer noise (check 3). The ELBO is a deterministic
    function of the document and x-reference.frozen_eps; the numpy oracle is the reparameterised
    whitened bound. No predictive is stored: GPc's predict draws its own samples (check 4).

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

from gp_scuderia.references import select_reference
X = np.asarray(src["data"]["X"], dtype=float)
y = np.asarray(src["data"]["Y"], dtype=float)
Z = np.asarray(src["inducing_inputs"], dtype=float)
_, src_ref, src_query = select_reference(
    src, profile_id="gpy@1.13.2", golden_rel="examples/dtcvar_ard_data.yaml", root=root)
_, src_ref_116, _ = select_reference(
    src, profile_id="gpy@1.16.0", golden_rel="examples/dtcvar_ard_data.yaml", root=root)
Xs = np.asarray(src_query["Xnew"], dtype=float)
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
gpy_bound = float(src_ref["log_likelihood"])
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
assert np.max(np.abs(ys_mean - np.asarray(src_ref["mean"]))) < 1e-7
assert np.max(np.abs(ys_var - np.asarray(src_ref["var"]))) < 1e-5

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
    "x-query": {"Xnew": Xs.tolist()},
    "x-reference": {
        "gpy@1.13.2": {
            "elbo": gpy_bound,
            "mean": src_ref["mean"],
            "var": src_ref["var"],
            "oracle": {"kind": "library", "framework": "gpy", "version": "1.13.2",
                       "label": "GPy collapsed dtcvar (examples/dtcvar_ard_data.yaml)",
                       "profile": "gpy@1.13.2"},
            # CIP-000B category B (deterministic sparse bound): atol + rtol * |elbo| = 1e-8 + 1e-6 * 24.55 = 2.46e-5
            "tolerance": {"elbo": 2.5e-5, "mean": 1e-7, "var": 1e-5},
            "x-note": "One layer, so there is no Monte Carlo term. q is the optimum of the whitened bound for these "
                      "hyperparameters, so the ELBO and predictive equal the collapsed sparse GP (asserted at generation).",
        },
        "gpy@1.16.0": {
            "elbo": float(src_ref_116["log_likelihood"]),
            "mean": src_ref_116["mean"],
            "var": src_ref_116["var"],
            "oracle": {"kind": "library", "framework": "gpy", "version": "1.16.0",
                       "install": "ci/pinned-gpy-1.16.0.txt",
                       "label": "GPy collapsed dtcvar (examples/dtcvar_ard_data.yaml)",
                       "profile": "gpy@1.16.0"},
            "tolerance": {"elbo": 2.5e-5, "mean": 1e-7, "var": 1e-5, "category": "B"},
            "x-note": "One layer, so there is no Monte Carlo term. q is the optimum of the whitened bound for these "
                      "hyperparameters, so the ELBO and predictive equal the collapsed sparse GP (asserted at generation).",
        },
    },
}
path = out / "deep_one_layer.yaml"
dump(doc, path)
to_json_twin(path)
print("deep_one_layer: elbo %.10f collapsed %.10f gpy %.10f" % (elbo, collapsed, gpy_bound))


# --- deep_two_layer: check 3 (frozen hidden-layer noise) -------------------
# Two layers, hidden width 2. The hidden noise is fixed, so the ELBO is a deterministic function of
# the document and the eps tensor (GPc: set_frozen_eps). The oracle below is written from the
# reparameterised bound, not from the C++: f_1 = X W_1 + mu_1 + sqrt(var_1) * eps, and the
# final-layer data term is averaged over the S samples. The predictive is not part of this golden:
# GPc's predict draws its own Monte Carlo samples (check 4, with Monte Carlo tolerances).

def _lower(rng, M, diag_lo, diag_hi):
    L = np.tril(np.round(rng.normal(0.0, 0.2, (M, M)), 3))
    L[np.diag_indices(M)] = np.round(rng.uniform(diag_lo, diag_hi, M), 3)
    return L


rng = np.random.default_rng(20261129)
X2 = np.array([[0.1, 0.2], [0.4, -0.3], [-0.5, 0.6], [0.7, 0.1], [-0.2, -0.8]])
Y2 = np.array([[0.3], [-0.1], [0.5], [0.2], [-0.4]])
Xs2 = np.array([[0.0, 0.0], [0.5, -0.5], [-0.3, 0.4]])
N2, S2, D1 = X2.shape[0], 10, 2

layer_specs = [
    {"kernel": {"type": "kern.rbf", "variance": 2.0, "lengthscale": [0.9, 1.3], "ARD": True},
     "Z": np.round(rng.normal(0.0, 0.8, (4, 2)), 3),
     "W": np.array([[0.6, -0.2], [0.3, 0.8]]),
     "m": np.round(rng.normal(0.0, 0.5, (4, D1)), 3),
     "L": [_lower(rng, 4, 0.5, 1.0) for _ in range(D1)],
     "dout": D1},
    {"kernel": {"type": "kern.rbf", "variance": 1.5, "lengthscale": [1.1, 0.8], "ARD": True},
     "Z": np.round(rng.normal(0.0, 0.8, (3, D1)), 3),
     "W": np.zeros((D1, 1)),          # the final layer's mean map is never applied (GPc); keep it zero
     "m": np.round(rng.normal(0.0, 0.5, (3, 1)), 3),
     "L": [_lower(rng, 3, 0.5, 1.0)],
     "dout": 1},
]
sig2_2 = 0.1
eps2 = np.round(rng.normal(0.0, 1.0, (S2, N2, D1)), 6)   # eps[k, n, j], flattened as (k*N + n)*D1 + j


def rbf_ard(A, B, kern):
    ls2 = np.asarray(kern["lengthscale"], dtype=float)
    d = (A[:, None, :] - B[None, :, :]) / ls2
    return kern["variance"] * np.exp(-0.5 * np.sum(d * d, -1))


def sparse_marginals(H, spec):
    """mu (N x Dout) and var (N x Dout) of a whitened sparse layer: f = A^T v, A = Lu^{-1} K_uf."""
    Z, kern, m = spec["Z"], spec["kernel"], spec["m"]
    Lu = np.linalg.cholesky(rbf_ard(Z, Z, kern))
    A = np.linalg.solve(Lu, rbf_ard(Z, H, kern))
    kd = kern["variance"]
    mu = A.T @ m
    var = np.empty((H.shape[0], spec["dout"]))
    for j in range(spec["dout"]):
        Sj = spec["L"][j] @ spec["L"][j].T
        var[:, j] = kd - np.sum(A * A, 0) + np.einsum("in,ij,jn->n", A, Sj, A)
    return mu, var


def whitened_kl(spec):
    M = spec["Z"].shape[0]
    kl = 0.0
    for j in range(spec["dout"]):
        Lj = spec["L"][j]
        mj = spec["m"][:, j]
        kl += 0.5 * (np.sum(Lj * Lj) + mj @ mj - M - 2.0 * np.sum(np.log(np.diag(Lj))))
    return kl


def deep_elbo_frozen(X, Y, specs, sig2, eps):
    S = eps.shape[0]
    data = 0.0
    for k in range(S):
        H = X
        for spec in specs[:-1]:
            mu, var = sparse_marginals(H, spec)
            H = H @ spec["W"] + mu + np.sqrt(np.maximum(var, 0.0)) * eps[k][:, :spec["dout"]]
        mu, var = sparse_marginals(H, specs[-1])
        data += np.sum(-0.5 * np.log(2 * np.pi * sig2) - 0.5 * ((Y - mu) ** 2 + var) / sig2)
    return data / S - sum(whitened_kl(s) for s in specs)


elbo2 = deep_elbo_frozen(X2, Y2, layer_specs, sig2_2, eps2)

doc2 = {
    "schema_version": "0.1",
    "type": "models.deep_gp",
    "input_dim": 2,
    "output_dim": 1,
    "inference": "vi",
    "layers": [],
    "likelihood": {"type": "likelihoods.gaussian", "variance": sig2_2},
    "monte_carlo": {"num_samples": S2, "seed": 3},
    "data": {"X": X2.tolist(), "Y": Y2.tolist()},
    "x-query": {"Xnew": Xs2.tolist(), "frozen_eps": eps2.reshape(-1).tolist()},
    "x-reference": {
        "independent@deep_frozen_eps": {
            "elbo": float(elbo2),
            "oracle": {"kind": "independent", "method": "deep_frozen_eps",
                       "label": "numpy reparameterised whitened bound with frozen eps (scripts/make_deep_goldens.py)",
                       "profile": "independent@deep_frozen_eps"},
            "tolerance": {"elbo": 1e-6},
            "x-note": "Check 3 of CIP-0008: the hidden-layer noise is frozen, so the bound is deterministic. "
                      "No predictive reference: GPc predict draws its own samples (check 4).",
        },
    },
}
for spec in layer_specs:
    doc2["layers"].append({
        "kernel": spec["kernel"],
        "inducing": {"family": "points", "z": spec["Z"].tolist()},
        "mean_map": {"type": "mean.linear", "weight": spec["W"].tolist()},
        "variational": {"family": "variational.gaussian", "whiten": True,
                        "q_mean": spec["m"].tolist(), "q_chol": [L.tolist() for L in spec["L"]]},
        "output_dim": spec["dout"],
    })
path2 = out / "deep_two_layer.yaml"
dump(doc2, path2)
to_json_twin(path2)
print("deep_two_layer: elbo %.10f (numpy, frozen eps)" % elbo2)
