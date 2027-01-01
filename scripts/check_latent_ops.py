"""Check the latent-variable runner operations bound and psi (CIP-0006), with GPy only.

1. Contract /3 task and result files validate; /1 and /2 files still do.
2. GPy's psi statistics agree with Monte Carlo expectations of the kernel under q(X)
   (a check that does not use GPy's own psi code), and with K(mu, Z) as S -> 0.
3. bound_without_kl at S -> 0 equals the sparse dtcvar log likelihood at inputs mu.
4. An adapter without the operation yields a refusal, and bound/psi must be requested alone.
5. The GPy adapter builds the model with one inference, so timings count no discarded update, and with
   the document's noise variance.
"""
import json, pathlib, sys
import numpy as np, yaml, jsonschema

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
from gp_scuderia import run, gpy_adapter as A

task_s = json.loads((root / "schemas/task.schema.json").read_text())
res_s = json.loads((root / "schemas/result.schema.json").read_text())
path = root / "examples/latent/bgplvm_rbf_ard.yaml"
doc = yaml.safe_load(path.read_text())
bad = 0


def check(label, ok):
    global bad
    print(("ok   " if ok else "FAIL ") + label)
    bad += not ok


for v, ops in ((1, None), (2, ["gradient"]), (3, ["bound"]), (3, ["psi"])):
    t = {"name": "a", "golden": "a.json"}
    if ops:
        t["operations"] = ops
    jsonschema.validate({"schema": "gp-scuderia-task/%d" % v, "tasks": [t]}, task_s)
check("task files /1 /2 /3 validate", True)

calls, inference = [], A._LIF.VarDTC.inference
A._LIF.VarDTC.inference = lambda *a, **kw: (calls.append(1), inference(*a, **kw))[1]
try:
    model = A._latent_from_wire(doc)
finally:
    A._LIF.VarDTC.inference = inference
check("the GPy adapter builds the model with one inference (%d)" % len(calls), len(calls) == 1)
check("the model has the document's noise variance",
      float(model.likelihood.variance[0]) == doc["likelihood"]["variance"])

out = {}
for op in ("bound", "psi"):
    out[op] = run.run_tasks(A.reference, [{"name": "g", "golden": str(path), "operations": [op]}],
                            A.gradient, A.bound, A.psi)["g"]
    jsonschema.validate({"schema": "gp-scuderia-result/3", "results": {"g": out[op]}}, res_s)
check("results validate against /3", True)
for op in out:
    assert op in out[op], out[op].get("error")
b, p = out["bound"]["bound"], out["psi"]["psi"]

rng = np.random.default_rng(0)
mu, S, Z = (np.array(x, float) for x in (doc["latent"]["mean"], doc["latent"]["variance"], doc["inducing_inputs"]))
var, ls = doc["kernel"]["variance"], np.array(doc["kernel"]["lengthscale"], float)


def k(a, b_):
    return var * np.exp(-0.5 * (((a[:, None, :] - b_[None]) / ls) ** 2).sum(-1))


n, m, N = len(mu), len(Z), 200000
ps1, ps2 = np.zeros((n, m)), np.zeros((m, m))
for i in range(n):
    x = mu[i] + np.sqrt(S[i]) * rng.standard_normal((N, mu.shape[1]))
    kz = k(x, Z)
    ps1[i] = kz.mean(0)
    ps2 += kz.T @ kz / N
check("psi0 equals the kernel variance per point", np.allclose(p["psi0"], var))
check("psi1 matches Monte Carlo (%.1e)" % np.abs(np.array(p["psi1"]) - ps1).max(), np.allclose(p["psi1"], ps1, rtol=5e-3, atol=5e-3))
check("psi2 matches Monte Carlo (%.1e)" % np.abs(np.array(p["psi2"]) - ps2).max(), np.allclose(p["psi2"], ps2, rtol=5e-3, atol=2e-2))

d0 = json.loads(json.dumps(doc))
d0["latent"]["variance"] = np.full_like(S, 1e-10).tolist()
check("psi1 -> K(mu, Z) as S -> 0", np.allclose(A.psi(d0)["psi1"], k(mu, Z), atol=1e-6))

sparse = {"schema_version": "0.1", "type": "models.sparse_gp_regression", "approximation": "dtcvar", "input_dim": mu.shape[1],
          "inducing_inputs": doc["inducing_inputs"], "kernel": doc["kernel"], "likelihood": doc["likelihood"],
          "data": {"X": mu.tolist(), "Y": doc["data"]["Y"]}}
b0 = A.bound(d0)["bound_without_kl"]
A.KUU_JITTER = 1e-6   # the latent path uses 1e-6 on every GPy release
ll = A.reference(sparse, mu.tolist())["log_likelihood"]
A.KUU_JITTER = None
check("bound_without_kl at S -> 0 equals dtcvar log likelihood (%.2e)" % abs(b0 - ll), abs(b0 - ll) < 1e-5)
check("kl is reported separately", abs(b["kl"] - 0.5 * np.sum(mu ** 2 + S - np.log(S) - 1)) < 1e-12)

from gp_scuderia.references import select_reference
_, ref, _query = select_reference(doc, golden_rel="examples/latent/bgplvm_rbf_ard.yaml", root=root)
tol = ref["tolerance"]
check("golden bound_without_kl reproduces within %.0e" % tol["bound_without_kl"], abs(b["bound_without_kl"] - ref["bound_without_kl"]) <= tol["bound_without_kl"])
check("golden kl reproduces within %.0e" % tol["kl"], abs(b["kl"] - ref["kl"]) <= tol["kl"])
check("golden psi statistics reproduce within %.0e" % tol["psi"],
      all(np.allclose(p[k_], ref[k_], atol=tol["psi"], rtol=0) for k_ in ("psi0", "psi1", "psi2")))
check("golden is a JSON twin of the YAML", json.loads((root / "examples/latent/bgplvm_rbf_ard.json").read_text()) == doc)
d1 = json.loads(json.dumps(doc)); d1["kernel"]["variance"] *= 1.01   # a perturbed model must break the match
check("perturbing the kernel variance moves the bound beyond tolerance",
      abs(A.bound(d1)["bound_without_kl"] - ref["bound_without_kl"]) > tol["bound_without_kl"])

r = run.run_tasks(A.reference, [{"name": "g", "golden": str(path), "operations": ["bound"]}])["g"]
check("no bound operation -> refusal", "refused" in r)
r = run.run_tasks(A.reference, [{"name": "g", "golden": str(path), "operations": ["bound", "psi"]}], None, A.bound, A.psi)["g"]
check("bound and psi together -> refusal", "refused" in r)

# The benchmark comparison must fail on a wrong answer, or a passing run proves nothing.
sys.path.insert(0, str(root / "scripts"))
import benchmarks as B
bad_psi = {"psi": {k_: (np.asarray(v_) * 1.001).tolist() for k_, v_ in p.items()}}
dev, _ = B.latent_deviation("psi", bad_psi, ref)
check("psi comparison flags a 0.1% error", all(dev[k_] > tol["psi"] for k_ in ("psi1", "psi2")))
dev, _ = B.latent_deviation("latent_bound", {"bound": {"bound_without_kl": b["bound_without_kl"] + 1e-2, "kl": b["kl"]}}, ref)
check("bound comparison flags an error of 1e-2", dev["bound_without_kl"] > tol["bound_without_kl"] and dev["kl"] == 0)
# A wrong shape must fail even where broadcasting would make the values agree.
dev, why = B.latent_deviation("psi", {"psi": p}, ref)
check("psi statistics of the right shape compare without a shape reason", why is None and all(dev[k_] <= tol["psi"] for k_ in dev))
for label, k_, v_ in (("psi0 as n x 1", "psi0", np.reshape(ref["psi0"], (-1, 1))),
                      ("psi0 as 1 x n", "psi0", np.reshape(ref["psi0"], (1, -1))),
                      ("psi0 as one number", "psi0", ref["psi0"][0]),
                      ("psi1 transposed", "psi1", np.transpose(ref["psi1"])),
                      ("psi2 per point, not summed", "psi2", np.broadcast_to(ref["psi2"], (n, m, m)))):
    dev, why = B.latent_deviation("psi", {"psi": {**p, k_: np.asarray(v_).tolist()}}, ref)
    check("psi comparison refuses " + label, dev[k_] == float("inf") and why.startswith(k_ + " has shape"))

# GPc's adapter converts GPc's n x 1 psi0 and nothing else (a stand-in for gpc, so no build is needed).
import types
from gp_scuderia import gpc_adapter
native = {}
interchange = types.SimpleNamespace(from_wire=lambda d: d, psi=lambda model: native)
saved = {k_: sys.modules.get(k_) for k_ in ("gpc", "gpc.interchange")}
sys.modules["gpc"] = types.SimpleNamespace(interchange=interchange)
try:
    native = {**p, "psi0": np.reshape(p["psi0"], (-1, 1))}
    got = gpc_adapter.psi(doc)
    check("gpc adapter returns psi0 as a vector", np.array_equal(got["psi0"], p["psi0"]) and B.latent_deviation("psi", {"psi": got}, ref)[1] is None)
    for label, k_, v_ in (("1 x n psi0", "psi0", np.reshape(p["psi0"], (1, -1))), ("transposed psi1", "psi1", np.transpose(p["psi1"]))):
        native = {**p, k_: v_}
        check("gpc adapter leaves a %s to fail" % label, B.latent_deviation("psi", {"psi": gpc_adapter.psi(doc)}, ref)[1] is not None)
finally:
    for k_, v_ in saved.items():
        if v_ is None:
            sys.modules.pop(k_, None)
        else:
            sys.modules[k_] = v_
# A bound the runner writes as null is NaN: it fails, and a `known` entry does not excuse it.
dev, _ = B.latent_deviation("latent_bound", {"bound": {"bound_without_kl": None, "kl": 1.0}}, {"bound_without_kl": 1.0, "kl": 1.0})
rec = {"status": "mismatch", "deviation": dev}
B.apply_known(rec, "x")
check("a null bound is NaN, and is never known", np.isnan(dev["bound_without_kl"]) and dev["kl"] == 0.0 and not rec["ok"])
# Latent gradient: analytic against central differences, and the log-space mistake is caught.
g = A.gradient(doc); fd = A.gradient_fd(doc)
gtol = {"atol": 1e-4, "rtol": 1e-3}
dv, _ = B.gradient_deviation(g, fd, gtol)
check("latent gradient agrees with central differences (%.2g of tolerance)" % dv, dv < 0.1)
check("gradient keys include latent.mean, latent.variance, inducing_inputs",
      {"latent.mean", "latent.variance", "inducing_inputs"} <= set(g))
S_ = np.array(doc["latent"]["variance"])
wrong = dict(g); wrong["latent.variance"] = (np.array(g["latent.variance"]) * S_).tolist()   # dL/dlog S
dv, _ = B.gradient_deviation(wrong, g, gtol)
check("gradient comparison flags dL/dlog S in place of dL/dS", dv > 1)
r = run.run_tasks(A.reference, [{"name": "g", "golden": str(path), "operations": ["gradient"]}], A.gradient)["g"]
check("runner returns the latent gradient", "gradient" in r and "latent.mean" in r["gradient"])

# The generator refuses NaN from GPy in each cross-check of a latent reference.
nan = float("nan")
for name, patch in (("psi_statistics", {"psi": lambda d, real=A.psi: {**real(d), "psi2": np.full_like(np.asarray(real(d)["psi2"]), nan)}}),
                    ("gplvm_collapse_to_sparse", {"bound": lambda d, real=A.bound: {**real(d), "bound_without_kl": nan}}),
                    ("gplvm_gradient_agreement", {"gradient": lambda d, real=A.gradient: {**real(d), "likelihood.variance": nan}})):
    bench_ = next(b_ for b_ in B.benchmarks() if b_["name"] == name)
    made = B.make_latent_model(bench_, bench_["cases"][0], 0)
    made = made[0] if isinstance(made, tuple) else made
    saved = {k_: getattr(A, k_) for k_ in patch}
    B.latent_reference(bench_, made)      # the unpatched reference is accepted
    for k_, f_ in patch.items():
        setattr(A, k_, f_)
    try:
        B.latent_reference(bench_, made); refused = False
    except SystemExit:
        refused = True
    finally:
        for k_, f_ in saved.items():
            setattr(A, k_, f_)
    check("the generator refuses a NaN in %s" % name, refused)

# a framework that declares only `gradient` (sparse regression) must not be sent latent documents
sys.path.insert(0, str(root / "scripts"))
import benchmarks as B
ok_all = ("latent_gradient", "psi", "latent_bound", "latent_timing")
gated = (all(B.latent_gate({"operations": ["gradient"]}, k) for k in ok_all)
         and not any(B.latent_gate({"operations": ["gradient", "bound", "psi"]}, k) for k in ok_all)
         and B.latent_gate({"operations": ["bound"]}, "psi") == ["the framework file declares no psi operation"])
check("latent benchmarks are gated on `bound` plus their own operation", gated)

sys.exit(1 if bad else 0)

