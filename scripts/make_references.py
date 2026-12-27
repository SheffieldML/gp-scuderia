"""Generate structured x-reference blocks using a named reference profile (CIP-000E).

Usage:
  python scripts/make_references.py --profile gpy@1.13.2
  python scripts/make_references.py --profile gpy@1.13.2 --only ftc_rbf_white

Refuses to write when the installed framework/numpy/scipy versions do not match the
profile's declared pins. Rewrites YAML and JSON twins.
"""
import argparse
import importlib.metadata as md
import pathlib
import sys

import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
from gp_scuderia import load, dump, to_json_twin
from gp_scuderia import gpy_adapter
from gp_scuderia._common import UnsupportedByFramework
from gp_scuderia.paths import refuse_installed, root as _data_root
from gp_scuderia.references import load_profiles, is_structured_reference
sys.path.insert(0, str(root / "scripts"))
from benchmarks import gradient_deviation

root = _data_root()

XNEW = {1: [[-1.5], [0.5], [3.0]], 2: [[-1.0, 0.0], [0.5, 0.5], [2.0, 1.5]]}
XNEW_BY_NAME = {"ftc_icm": [[0.7, 0], [0.7, 1], [3.0, 1]],
                "ftc_lcm": [[0.7, 0], [0.7, 1], [0.7, 2], [3.0, 2]]}
# gpy@1.13.2 is the previous profile and keeps the records it has.
GRADIENT_PROFILES = {"gpy@1.16.0"}
DEFAULT_NAMES = ["ftc_rbf_white", "dtcvar_ard_data", "ftc_prod_matern52", "fitc_matern52",
                 "ftc_standardize", "dtcvar_mean_constant", "ftc_icm", "ftc_lcm",
                 "laplace_bernoulli", "laplace_poisson"]


def _pkg_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def guard_environment(profile):
    oracle = profile["oracle"]
    if oracle.get("kind") != "library":
        return
    fw = oracle["framework"]
    dist = {"gpy": "GPy", "gpflow": "gpflow"}.get(fw, fw)
    installed = _pkg_version(dist)
    want = oracle.get("version")
    if installed != want:
        raise SystemExit("refusing to generate %s: installed %s==%s, profile wants %s"
                         % (profile["id"], dist, installed, want))
    for key, dist_name in (("numpy", "numpy"), ("scipy", "scipy")):
        want_v = oracle.get(key)
        if not want_v:
            continue
        got = _pkg_version(dist_name)
        if got != want_v:
            raise SystemExit("refusing to generate %s: installed %s==%s, profile wants %s"
                             % (profile["id"], dist_name, got, want_v))


def _query_and_base(doc, name):
    query = dict(doc.get("x-query") or {})
    if "Xnew" not in query:
        legacy = (doc.get("x-reference") or {}).get("Xnew")
        query["Xnew"] = legacy if legacy is not None else XNEW_BY_NAME.get(name, XNEW[doc["input_dim"]])
    return query


def write_structured(doc, profile_id, record, query):
    existing = doc.get("x-reference") or {}
    if is_structured_reference(existing):
        structured = {k: v for k, v in existing.items() if k not in ("Xnew", "frozen_eps")}
    else:
        structured = {}
    structured[profile_id] = record
    doc["x-query"] = query
    doc["x-reference"] = structured


def add_gradient(profile, name, doc, record, tolerance):
    """Store wire-unit gradients where the profile declares them and the gradient contract covers the
    model (CIP-000E decision 4). Refuses to write one that disagrees with central differences."""
    if profile["id"] not in GRADIENT_PROFILES:
        return
    try:
        g = gpy_adapter.gradient(doc)
    except UnsupportedByFramework as e:
        print("  no gradient stored for %s: %s" % (name, e))
        return
    worst, why = gradient_deviation(g, gpy_adapter.gradient_fd(doc), {"rtol": 1e-4, "atol": 1e-5})
    if why or worst > 1.0:
        raise SystemExit("%s: analytic gradient disagrees with central differences (%.2g; %s)" % (name, worst, why))
    record["gradient"] = g
    record["tolerance"]["gradient"] = tolerance


def make_prediction_golden(path, profile):
    name = path.stem
    doc = load(path)
    query = _query_and_base(doc, name)
    # Strip previous numbers for this profile only; keep side-by-side others.
    # The adapter reads jitters from x-reference, so compute from a document without one: another
    # profile's record must not set this profile's convention.
    bare = {**{k: v for k, v in doc.items() if k != "x-reference"}, "x-query": query}
    ref = gpy_adapter.reference(bare, query["Xnew"])
    record = {k: v for k, v in ref.items() if k not in ("Xnew", "provider")}
    oracle = dict(profile["oracle"])
    oracle["jitter"] = gpy_adapter.oracle_jitter()
    oracle["profile"] = profile["id"]
    record["oracle"] = oracle
    record["tolerance"] = {"log_likelihood": 1e-4, "mean": 1e-7, "var": 1e-5, "category": "A"}
    add_gradient(profile, name, bare, record, {"rtol": 1e-5, "atol": 1e-8})   # as benchmarks/gradient_agreement.yaml
    if doc.get("approximation") == "fitc":
        record["tolerance"]["mean"] = 1e-6
    if doc.get("inference") == "laplace":     # outside the gradient contract
        record["tolerance"] = {"log_likelihood": 1e-6, "mean": 1e-6, "var": 1e-6, "category": "A"}
    write_structured(doc, profile["id"], record, query)
    dump(doc, path)
    to_json_twin(path)
    print(name, record["log_likelihood"], record["mean"])


def make_bgplvm(profile):
    rng = np.random.default_rng(6)
    n, q, d, m = 8, 2, 3, 4
    mu = np.round(rng.standard_normal((n, q)), 3)
    S = np.round(rng.uniform(0.1, 0.6, (n, q)), 3)
    Z = np.round(rng.standard_normal((m, q)), 3)
    W = rng.standard_normal((q, d))
    Y = np.round(np.sin(mu @ W) + 0.1 * rng.standard_normal((n, d)), 3)
    doc = {"schema_version": "0.1", "type": "models.bayesian_gplvm", "approximation": "dtcvar",
           "inducing_inputs": Z.tolist(),
           "kernel": {"type": "kern.rbf", "variance": 1.5, "lengthscale": [0.9, 1.7], "ARD": True},
           "likelihood": {"type": "likelihoods.gaussian", "variance": 0.05},
           "latent": {"dim": q, "mean": mu.tolist(), "variance": S.tolist(), "prior": {"type": "standard_normal"}},
           "data": {"Y": Y.tolist()}}
    b, ps = gpy_adapter.bound(doc), gpy_adapter.psi(doc)
    oracle = dict(profile["oracle"])
    oracle["profile"] = profile["id"]
    record = {**b, "psi0": np.asarray(ps["psi0"]).tolist(), "psi1": np.asarray(ps["psi1"]).tolist(),
              "psi2": np.asarray(ps["psi2"]).tolist(), "oracle": oracle,
              "tolerance": {"bound_without_kl": 1e-4, "kl": 1e-10, "psi": 1e-8, "category": "A"}}
    add_gradient(profile, "bgplvm_rbf_ard", doc, record, {"rtol": 1e-3, "atol": 1e-4})   # as benchmarks/gplvm_gradient_agreement.yaml
    write_structured(doc, profile["id"], record, {})
    p = root / "examples" / "latent" / "bgplvm_rbf_ard.yaml"
    p.parent.mkdir(exist_ok=True)
    dump(doc, p)
    to_json_twin(p)
    print("bgplvm_rbf_ard", b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, help="reference profile id, e.g. gpy@1.13.2")
    ap.add_argument("--only", nargs="*", help="optional golden stems to regenerate")
    a = ap.parse_args()
    refuse_installed(root)
    profiles, _ = load_profiles(root)
    if a.profile not in profiles:
        raise SystemExit("unknown profile %s" % a.profile)
    profile = profiles[a.profile]
    if profile["status"] == "retired":
        raise SystemExit("refusing to generate retired profile %s" % a.profile)
    guard_environment(profile)
    names = a.only or DEFAULT_NAMES
    for name in names:
        if name == "bgplvm_rbf_ard":
            make_bgplvm(profile)
            continue
        path = root / "examples" / (name + ".yaml")
        if not path.exists():
            path = root / "examples" / "latent" / (name + ".yaml")
        if not path.exists():
            raise SystemExit("golden not found: %s" % name)
        make_prediction_golden(path, profile)
    if not a.only:
        make_bgplvm(profile)


if __name__ == "__main__":
    main()
