"""Accuracy benchmarks (CIP-0003): seeded models, oracle references, every framework.

    python scripts/benchmarks.py generate --out DIR          # needs GPy (the oracle)
    python scripts/benchmarks.py run FRAMEWORK --data DIR [--mode M] [--json out.json]

`generate` expands benchmarks/*.yaml into wire models (YAML and JSON twin) with an x-reference
computed by the oracle. `run` sends the cases a framework can run (capabilities from
frameworks/<name>.yaml, features derived from the model as in compare.py) through the runner
contract and compares with the references. A case outside the framework's capabilities is
`skipped`. A benchmark may list `known: {framework: {case: reason}}`; a mismatch recorded there is
`known` and does not fail the build, but a known case that starts to match is reported as an
unexpected pass so the entry gets removed. A refusal, an error or a result that is not finite is never
`known`. A reason may instead be
`{why: ..., fixed_by: feature}`, which stops applying once the oracle GPy reports that feature in
x-reference.oracle_features, or `{why: ..., introduced_by: feature}`, which applies only once it does.
A reason that starts with `intermittent:` depends on rounding, so a match is accepted too.
"""
import argparse, copy, itertools, json, os, pathlib, platform, sys, time
import numpy as np, yaml

from .. import load, dump, to_json_twin
from ..paths import root as _data_root
from . import frameworks as F
from .harness import launch, versions, THREAD_VARS

root = _data_root()


def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


_AXIS_ID = {"n": "n%d", "input_dim": "d%d", "inducing": "M%d"}


def latent_gate(framework, kind):
    """Reasons a framework cannot run a latent-variable benchmark of this kind (empty: it can).

    The collapsed bound is the least a GP-LVM framework must provide, so every latent kind needs `bound` as well as
    its own operation. Without this, a framework that declares only `gradient` (for sparse regression) would be sent
    a Bayesian GP-LVM document it cannot read.
    """
    ops = framework.get("operations", [])
    need = ["bound"] if LATENT_KINDS[kind] == "bound" else ["bound", LATENT_KINDS[kind]]
    return ["the framework file declares no %s operation" % o for o in need if o not in ops]


TIERS = ("pr", "scheduled", "deep")
MONTE_CARLO_HANDLING = ("analytic", "frozen_noise", "standard_error")


def is_deep(b):
    return b.get("tier") == "deep"


def admit(b):
    """Refuse a benchmark the loader cannot run as declared (CIP-0008, admission rule).

    A benchmark's `tier` is either absent (the main suite, selected per case by `tiers`) or `deep`. A deep
    benchmark must say how it handles Monte Carlo error: `analytic` and `frozen_noise` are deterministic by
    construction; `standard_error` must give the number of standard errors (`se_factor`) a comparison may use.
    It must also list the model types it requires, so a framework file can decline it.
    """
    tier = b.get("tier")
    if tier is None:
        return b
    if tier != "deep":
        raise ValueError("%s: a benchmark's tier is absent or deep; pr and scheduled are per-case tiers" % b.get("name"))
    name = b.get("name", "?")
    mc = b.get("monte_carlo")
    handling = mc.get("handling") if isinstance(mc, dict) else None
    if handling not in MONTE_CARLO_HANDLING:
        raise ValueError("%s: a deep benchmark must state monte_carlo.handling, one of %s"
                         % (name, list(MONTE_CARLO_HANDLING)))
    if handling == "standard_error" and not (isinstance(mc.get("se_factor"), (int, float)) and mc["se_factor"] > 0):
        raise ValueError("%s: monte_carlo.handling standard_error needs se_factor > 0" % name)
    models = (b.get("requires") or {}).get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("%s: a deep benchmark must list requires.models" % name)
    return b


def bench_in_tier(b, tier):
    """Whether a benchmark is generated for a tier (None: no tier filter). Deep benchmarks belong to the
    deep tier only; the main suite's benchmarks belong to every other tier."""
    return tier is None or is_deep(b) == (tier == "deep")


def golden_in_tier(doc, tier):
    """Whether a golden is run for a tier. A deep golden is run by the deep workflow and nowhere else."""
    return (doc.get("x-benchmark-tier") == "deep") == (tier == "deep")


def model_gaps(framework, doc):
    """Model types a golden requires that the framework file does not declare (empty: none)."""
    declared = framework.get("models", [])
    return [m for m in (doc.get("x-requires") or {}).get("models", []) if m not in declared]


def expand_grid(b):
    """Expand `grid` (axis: values) into cases. `tiers` lists, per tier, the axis values it keeps;
    the `scheduled` tier is always everything. Each case records the tiers it belongs to. A deep benchmark's
    cases belong to the deep tier only."""
    if "grid" not in b:
        return b
    axes = list(b["grid"]); tiers = b.get("tiers", {}); cases = []
    for vals in itertools.product(*[b["grid"][a] for a in axes]):
        pt = dict(zip(axes, vals))
        cid = "_".join(_AXIS_ID[a] % pt[a] if a in _AXIS_ID else str(pt[a]) for a in axes)
        if is_deep(b):
            member = ["deep"]
        else:
            member = ["scheduled"] + [t for t, sel in tiers.items() if all(pt[a] in v for a, v in sel.items())]
        cases.append({"id": cid, **pt, "tiers": member})
    return {**b, "cases": cases}


def benchmarks():
    return [admit(expand_grid(yaml.safe_load(p.read_text()))) for p in sorted((root / "benchmarks").glob("*.yaml"))]


def make_model(bench, case, index):
    """A wire model for one case. The seed depends on benchmark seed and case index only."""
    c = deep_merge(bench["base"], {k: v for k, v in case.items() if k != "id"})
    shared = bench.get("shared_data", False)   # every case sees the same data and nested inducing sets
    rng = np.random.default_rng([bench["seed"], 0 if shared else index])
    n, d = c["n"], c["input_dim"]
    if c.get("x") == "clustered":
        centres = rng.uniform(-3, 3, size=(4, d))
        X = centres[rng.integers(0, 4, n)] + 1e-3 * rng.standard_normal((n, d))
    elif c.get("x") == "duplicated":
        base = rng.uniform(-3, 3, size=((n + 1) // 2, d))
        X = np.repeat(base, 2, axis=0)[:n]
    else:
        X = rng.uniform(-3, 3, size=(n, d))
    if c.get("outputs"):        # the last column is the output index of a coregionalized model
        X[:, -1] = np.arange(n) % c["outputs"]
    Y = np.sin(X.sum(1, keepdims=True)) + 0.1 * rng.standard_normal((n, 1))
    if c.get("likelihood") == "bernoulli":
        Y = (Y + 0.3 * rng.standard_normal((n, 1)) > 0).astype(float)
    kind = "models.gp_regression" if c["approximation"] == "ftc" else "models.sparse_gp_regression"
    doc = {"schema_version": "0.1", "type": kind, "input_dim": d, "output_dim": 1,
           "approximation": c["approximation"], "kernel": c["kernel"],
           "likelihood": {"type": "likelihoods.gaussian", "variance": c.get("noise", 0.1)},
           "data": {"X": X.tolist(), "Y": Y.tolist()}}
    if c.get("likelihood") == "bernoulli":
        doc.update(type="models.gp", inference="laplace",
                   likelihood={"type": "likelihoods.bernoulli", "link": "probit"})
    if shared:
        perm = rng.permutation(n)               # drawn for every case, so the prefixes are nested
        Xnew = rng.uniform(-3, 3, size=(5, d)).tolist()
        if c.get("inducing"):
            doc["inducing_inputs"] = X[perm[:c["inducing"]]].tolist()
        return doc, Xnew
    if c.get("inducing"):
        doc["inducing_inputs"] = X[rng.choice(n, c["inducing"], replace=False)].tolist()
    Xnew = rng.uniform(-3, 3, size=(5, d))
    if c.get("outputs"):
        Xnew[:, -1] = np.arange(5) % c["outputs"]
    return doc, Xnew.tolist()


COND_MAX_N = 4000


def _stationary_K(kern, X):
    """Covariance matrix for rbf, matern32 and matern52 (ARD allowed); None for anything else."""
    t = kern["type"].split(".")[-1]
    if t not in ("rbf", "matern32", "matern52") or "parts" in kern:
        return None
    ell = np.broadcast_to(np.asarray(kern["lengthscale"], float), (X.shape[1],))
    Z = X / ell
    r2 = np.maximum(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1), 0.0)
    r = np.sqrt(r2)
    v = kern["variance"]
    if t == "rbf":
        return v * np.exp(-0.5 * r2)
    if t == "matern32":
        return v * (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
    return v * (1 + np.sqrt(5) * r + 5.0 / 3.0 * r2) * np.exp(-np.sqrt(5) * r)


def descriptors(doc, generator=None):
    """Meta-features of a generated case (CIP-0005). One implementation for every benchmark, so
    that real tasks and the guide in CIP-0004 can use the same numbers.

    signal_to_noise: kernel variance over noise variance at the generating parameters.
    lengthscale_over_spacing: median nearest-neighbour distance is measured in units of the
      lengthscale (per dimension, so ARD is respected) and inverted; large means smooth data.
    log10_condition: of K + noise I, only for n <= COND_MAX_N and stationary kernels.
    """
    X = np.asarray(doc["data"]["X"], float)
    n, d = X.shape
    kern = doc["kernel"]
    noise = doc["likelihood"].get("variance")      # none for non-Gaussian likelihoods
    out = {"n": n, "input_dim": d,
           "signal_to_noise": float(kern["variance"] / noise) if "variance" in kern and noise else None,
           "lengthscale_over_spacing": None, "log10_condition": None}
    if "lengthscale" in kern and "parts" not in kern:
        ell = np.broadcast_to(np.asarray(kern["lengthscale"], float), (d,))
        Z = X / ell
        from scipy.spatial.distance import cdist
        idx = np.arange(n) if n <= COND_MAX_N else np.sort(np.random.default_rng(0).choice(n, COND_MAX_N, replace=False))
        nn = np.empty(len(idx))
        for lo in range(0, len(idx), 500):     # chunked: n x n x d would not fit in memory
            sel = idx[lo:lo + 500]
            D = cdist(Z[sel], Z)
            D[np.arange(len(sel)), sel] = np.inf
            nn[lo:lo + 500] = D.min(1)
        # duplicated inputs give a zero distance; spacing is then taken over the distinct pairs
        nn = nn[nn > 0]
        if len(nn):
            out["lengthscale_over_spacing"] = float(1.0 / np.median(nn))
    if n <= COND_MAX_N and noise:
        K = _stationary_K(kern, X)
        if K is not None:
            ev = np.linalg.eigvalsh(K + noise * np.eye(n))
            out["log10_condition"] = float(np.log10(ev[-1] / max(ev[0], np.finfo(float).tiny)))
    if generator:
        out["generator"] = generator
    return out


def check_properties(bench, ll):
    """Properties of a family of cases (CIP-0005), from the log likelihoods a framework returned.

    ll maps case id to log likelihood, with None for a case the framework did not run. Asserted:
    each DTCVar value is a lower bound on the exact value, and DTCVar does not decrease as the
    nested inducing set grows. Reported only: the FITC minus exact gap and both curves in M, which
    describe approximation quality but are not guaranteed by theory.
    A mismatch that involves a non-finite value lists it under `non_finite`, so `known` cannot excuse it.
    Returns (records, table); a record is {property, status, ok, reason}.
    """
    p = bench["properties"]; exact = ll.get(p["exact"])
    # roundoff allowance: absolute, plus relative to the size of the log likelihood (GPy's own
    # DTCVar exceeds the exact value by 4e-6 at M=512, n=2000, where |LL| is about 2000)
    slack = p.get("slack", 1e-6) + p.get("rel_slack", 1e-8) * abs(exact if exact is not None and np.isfinite(exact) else 0.0)
    sizes = p["sizes"]
    dv = {m: ll.get("dtcvar_%d" % m) for m in sizes}
    ft = {m: ll.get("fitc_%d" % m) for m in sizes}
    recs = []

    def rec(name, status, reason="", used=()):
        recs.append({"benchmark": bench["name"], "case": name, "name": "%s__%s" % (bench["name"], name),
                     "status": status, "ok": status in ("match", "skipped"), "reason": reason})
        wrong = [c for c, v in used if not np.isfinite(v)]
        if wrong:
            recs[-1]["non_finite"] = wrong
    have = [m for m in sizes if dv[m] is not None]
    used = [("dtcvar_%d" % m, dv[m]) for m in have]
    if exact is None or not have:
        rec("dtcvar_lower_bound", "skipped", "needs the exact case and at least one DTCVar case")
    else:
        # a non-finite value satisfies no inequality, so it is a violation
        viol = [(m, dv[m] - exact) for m in have if not (np.isfinite([dv[m], exact]).all() and dv[m] <= exact + slack)]
        rec("dtcvar_lower_bound", "mismatch" if viol else "match",
            "DTCVar exceeds the exact log likelihood at M=%s by %s" % tuple(map(str, (viol[0][0], "%.3g" % viol[0][1]))) if viol else "",
            [(p["exact"], exact)] + used)
    if len(have) < 2:
        rec("dtcvar_monotone_in_M", "skipped", "needs at least two DTCVar cases")
    else:
        viol = [(a, b, dv[a] - dv[b]) for a, b in zip(have, have[1:])
                if not (np.isfinite([dv[a], dv[b]]).all() and dv[b] >= dv[a] - slack)]
        rec("dtcvar_monotone_in_M", "mismatch" if viol else "match",
            "DTCVar falls from M=%d to M=%d by %.3g" % viol[0] if viol else "", used)
    table = {"exact": exact, "rows": [{"M": m, "dtcvar": dv[m], "fitc": ft[m],
             "fitc_gap": (ft[m] - exact) if ft[m] is not None and exact is not None else None} for m in sizes]}
    return recs, table


def oracle_gradient(doc, Xnew):
    """GPy's analytic gradient, cross-checked against central differences of GPy's own log
    likelihood. The generator refuses to emit a reference the two disagree on (relative 1e-4,
    with an absolute floor of 1e-6 for gradients near zero)."""
    from gp_scuderia import gpy_adapter
    doc = dict(doc); doc["x-reference"] = {"Xnew": Xnew}
    a, fd = gpy_adapter.gradient(doc), gpy_adapter.gradient_fd(doc)
    rel = [np.max(np.abs(np.atleast_1d(a[k]) - np.atleast_1d(fd[k])) / (1e-6 + np.abs(np.atleast_1d(fd[k])))) for k in a]
    worst = float(np.max(rel))      # np.max keeps a NaN
    if not worst <= 1e-4:
        raise SystemExit("oracle gradient disagrees with finite differences (max rel %.2g) for %s" % (worst, doc.get("x-descriptors")))
    return {k: (np.asarray(v).tolist() if np.ndim(v) else float(v)) for k, v in a.items()}, worst


def gradient_deviation(g, ref, tol):
    """Worst |a - r| / (atol + rtol |r|) over every wire parameter; 1.0 is the tolerance. Missing
    or extra keys, a different vector length, or a non-finite entry make the deviation infinite."""
    if set(g) != set(ref):
        return float("inf"), "parameter keys differ: %s" % sorted(set(g) ^ set(ref))
    worst = 0.0
    for k, r in ref.items():
        a, r = np.atleast_1d(np.asarray(g[k], float)), np.atleast_1d(np.asarray(r, float))
        if a.shape != r.shape:
            return float("inf"), "%s has shape %s, expected %s" % (k, a.shape, r.shape)
        if not (np.isfinite(a).all() and np.isfinite(r).all()):     # max() would drop a NaN
            return float("inf"), "%s is not finite" % k
        worst = max(worst, float(np.max(np.abs(a - r) / (tol["atol"] + tol["rtol"] * np.abs(r)))))
    return worst, None


LATENT_KINDS = {"latent_bound": "bound", "latent_collapse": "bound", "psi": "psi", "latent_gradient": "gradient", "latent_timing": "bound"}   # kind -> runner operation


def make_latent_model(bench, case, index):
    """A wire Bayesian GP-LVM at fixed q(X), Z and parameters (CIP-0006). The seed depends on the
    benchmark seed and case index only. `s_value` fixes S (the collapse limit); `s_range` sets its range."""
    c = deep_merge(bench["base"], {k: v for k, v in case.items() if k != "id"})
    rng = np.random.default_rng([bench["seed"], index])
    n, q, d, m = c["n"], c["latent_dim"], c["output_dim"], c["inducing"]
    mu = rng.standard_normal((n, q))
    lo, hi = c.get("s_range", [0.1, 0.6])
    S = rng.uniform(lo, hi, (n, q))
    if "s_value" in c:
        S = np.full((n, q), float(c["s_value"]))
    Z = rng.standard_normal((m, q))
    Y = np.sin(mu @ rng.standard_normal((q, d))) + 0.1 * rng.standard_normal((n, d))
    return {"schema_version": "0.1", "type": "models.bayesian_gplvm", "approximation": "dtcvar",
            "inducing_inputs": Z.tolist(), "kernel": c["kernel"],
            "likelihood": {"type": "likelihoods.gaussian", "variance": c["noise"]},
            "latent": {"dim": q, "mean": mu.tolist(), "variance": S.tolist(), "prior": {"type": "standard_normal"}},
            "data": {"Y": Y.tolist()}}


def latent_descriptors(doc, generator):
    """Meta-features of a latent case. Gauge-free: sizes and signal-to-noise only."""
    k = doc["kernel"]
    return {"n": len(doc["latent"]["mean"]), "latent_dim": doc["latent"]["dim"],
            "output_dim": len(doc["data"]["Y"][0]), "inducing": len(doc["inducing_inputs"]),
            "signal_to_noise": float(k["variance"] / doc["likelihood"]["variance"]), "generator": generator}


def _kernel_fn(kern):
    """k(X, Z) for the kernels with a quadrature oracle: rbf (ARD allowed) and linear."""
    t = kern["type"].split(".")[-1]
    v = kern["variance"]
    if t == "rbf":
        ell = np.asarray(kern["lengthscale"], float)
        return lambda A, B: v * np.exp(-0.5 * (((A[..., :, None, :] - B[None, :, :]) / ell) ** 2).sum(-1))
    if t == "linear":
        return lambda A, B: v * np.einsum("...ik,jk->...ij", A, B)
    raise SystemExit("no quadrature oracle for kernel %s" % kern["type"])


def gauss_hermite_psi(doc, nodes=48):
    """psi0, psi1 and psi2 as expectations of the kernel under q(X), by tensor Gauss-Hermite
    quadrature. Independent of every framework: it uses only the kernel and q(X)."""
    mu, S = np.asarray(doc["latent"]["mean"], float), np.asarray(doc["latent"]["variance"], float)
    Z = np.asarray(doc["inducing_inputs"], float)
    n, q = mu.shape
    if q > 3:
        raise SystemExit("Gauss-Hermite oracle limited to latent dimension 3")
    t, w = np.polynomial.hermite.hermgauss(nodes)
    w = w / np.sqrt(np.pi)
    grid = np.array(list(itertools.product(range(nodes), repeat=q)))
    T, W = t[grid], np.prod(w[grid], axis=1)            # (G, q), (G,)
    k = _kernel_fn(doc["kernel"])
    psi0, psi1, psi2 = np.zeros(n), np.zeros((n, len(Z))), np.zeros((len(Z), len(Z)))
    for i in range(n):
        X = mu[i] + np.sqrt(2 * S[i]) * T                 # (G, q)
        Kxz = k(X, Z)                                      # (G, m)
        psi1[i] = W @ Kxz
        psi2 += (Kxz * W[:, None]).T @ Kxz
        if doc["kernel"]["type"].endswith("rbf"):
            psi0[i] = doc["kernel"]["variance"]
        else:
            psi0[i] = W @ (doc["kernel"]["variance"] * (X ** 2).sum(1))
    return {"psi0": psi0, "psi1": psi1, "psi2": psi2}


def latent_reference(bench, doc):
    """Oracle reference for a latent case, refused if its independent cross-check fails."""
    from gp_scuderia import gpy_adapter
    kind = bench["kind"]
    if kind in ("latent_bound", "latent_timing"):
        ref = gpy_adapter.bound(doc); ref["oracle"] = "GPy"
    elif kind == "latent_collapse":
        mu = doc["latent"]["mean"]
        sparse = {"schema_version": "0.1", "type": "models.sparse_gp_regression", "input_dim": doc["latent"]["dim"],
                  "output_dim": len(doc["data"]["Y"][0]), "approximation": "dtcvar",
                  "inducing_inputs": doc["inducing_inputs"], "kernel": doc["kernel"], "likelihood": doc["likelihood"],
                  "data": {"X": mu, "Y": doc["data"]["Y"]}}
        gpy_adapter.KUU_JITTER = 1e-6   # the latent path uses 1e-6 on every GPy release
        try:
            ll = gpy_adapter.reference(sparse, [[0.0] * doc["latent"]["dim"]])["log_likelihood"]
        finally:
            gpy_adapter.KUU_JITTER = None
        own = gpy_adapter.bound(doc)["bound_without_kl"]
        if not abs(own - ll) <= 1e-6:      # also refuses NaN
            raise SystemExit("GPy's latent bound %.10g differs from its sparse GP %.10g in the collapse limit" % (own, ll))
        ref = {"bound_without_kl": ll, "oracle": "GPy sparse GP (dtcvar) at inputs mu; no psi statistic involved"}
    elif kind == "latent_gradient":
        a, fd = gpy_adapter.gradient(doc), gpy_adapter.gradient_fd(doc)
        worst, why = gradient_deviation(a, fd, bench["tolerance"]["gradient"])   # 1.0 is the benchmark tolerance
        if why or not worst <= 0.1:
            raise SystemExit("GPy's latent gradient disagrees with finite differences (%.2g of the tolerance; %s) for %s"
                             % (worst, why, doc.get("x-descriptors")))
        ref = {"gradient": a, "gradient_fd_deviation_over_tolerance": worst,
               "oracle": "GPy analytic gradient of bound_without_kl - kl, checked against central differences"}
    else:
        gh, gp = gauss_hermite_psi(doc), gpy_adapter.psi(doc)
        worst = float(np.max([np.max(np.abs(gh[k] - np.asarray(gp[k]))) for k in gh]))      # np.max keeps a NaN
        if not worst <= 1e-7:
            raise SystemExit("GPy psi statistics differ from Gauss-Hermite by %.3g" % worst)
        ref = {k: v.tolist() for k, v in gh.items()}
        ref.update(oracle="Gauss-Hermite quadrature, 48 nodes per dimension (cross-checked against GPy to 1e-7)",
                   oracle_gpy_maxabs=worst)
    ref["tolerance"] = bench["tolerance"]
    return ref


def latent_deviation(kind, g, ref):
    """({quantity: worst absolute deviation}, reason) between a framework's result and the reference.

    Shapes must be equal: psi0 (n), psi1 (n x m), psi2 (m x m). NumPy would otherwise broadcast, for
    example psi0 as n x 1 against n, and compare values that do not correspond. A different shape makes
    the deviation infinite, and the reason says so. An adapter converts its framework's own layout."""
    if kind == "psi":
        dev, wrong = {}, []
        for k in ("psi0", "psi1", "psi2"):
            a, r = np.asarray(g["psi"][k], float), np.asarray(ref[k], float)
            if a.shape != r.shape:
                dev[k] = float("inf")
                wrong.append("%s has shape %s, expected %s" % (k, a.shape, r.shape))
            else:
                dev[k] = float(np.max(np.abs(a - r)))
        return dev, "; ".join(wrong) or None
    return {k: float(abs(_numbers(g["bound"][k]) - ref[k])) for k in ("bound_without_kl", "kl") if k in ref}, None


def known_reasons(benches, oracle_features):
    """{(framework, benchmark__case): reason} for the `known` entries that apply to this oracle."""
    known = {}
    for b in benches:
        for f, cases in (b.get("known") or {}).items():
            for cid, why in cases.items():
                if isinstance(why, dict):
                    if why.get("fixed_by") in oracle_features:
                        continue
                    if "introduced_by" in why and why["introduced_by"] not in oracle_features:
                        continue
                    why = why["why"]
                known[(f, "%s__%s" % (b["name"], cid))] = why
    return known


def apply_known(rec, reason):
    """Settle the status and `ok` of a compared case or property, given its `known` reason (None if it has none).

    Only a mismatch between finite numbers can be known. A refusal or an error means nothing was compared, so
    it still fails. So does a NaN or infinite result, which no difference of convention explains. A deviation is
    also infinite when the shapes or parameter names differ, and then there is nothing to compare either."""
    wrong = rec.get("non_finite") or [k for k, v in rec.get("deviation", {}).items() if not np.isfinite(v)]
    if reason and rec["status"] == "mismatch" and wrong:
        why = " (%s)" % rec["detail"] if rec.get("detail") else ""
        rec.update(ok=False, reason="not finite: %s%s; a known difference does not cover this" % (", ".join(wrong), why))
    elif reason and rec["status"] == "mismatch":
        rec.update(status="known", reason=reason, ok=True)
    elif reason and rec["status"] == "match" and reason.startswith("intermittent:"):
        rec.update(reason="known intermittent difference, did not occur on this run", ok=True)
    elif reason and rec["status"] == "match":
        rec.update(ok=False, reason="known failure now matches; remove it from the benchmark")
    else:
        rec["ok"] = rec["status"] == "match"


def _numbers(v):
    """A runner's value as a float array. A missing number, which some JSON writers use for NaN (null, or the
    string "NaN"), becomes NaN and so fails the comparison."""
    return np.asarray(v, float)


def generate(out, tier=None):
    import jsonschema
    from gp_scuderia import gpy_adapter
    schema = json.loads((root / "schemas" / "model.schema.json").read_text())
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    for bench in benchmarks():
        if not bench_in_tier(bench, tier):
            continue
        if is_deep(bench):
            # Deep goldens need a reference that is not a GP oracle (CIP-0008 step 4); refuse until it exists.
            raise NotImplementedError("%s: deep golden generation arrives with the deep reference (CIP-0008 step 4)"
                                      % bench["name"])
        for i, case in enumerate(bench["cases"]):
            if tier and "tiers" in case and tier not in case["tiers"]:
                continue
            if bench.get("kind") in LATENT_KINDS:
                doc = make_latent_model(bench, case, i)
                jsonschema.validate(doc, schema)
                doc["x-descriptors"] = latent_descriptors(doc, {"benchmark": bench["name"], "case": case["id"],
                                                                "seed": [bench["seed"], i]})
                doc["x-benchmark-kind"] = bench["kind"]
                if "tiers" in case:
                    doc["x-tiers"] = case["tiers"]
                doc["x-reference"] = latent_reference(bench, doc)
                p = out / ("%s__%s.yaml" % (bench["name"], case["id"]))
                dump(doc, p); to_json_twin(p)
                print("generated", p.stem)
                continue
            doc, Xnew = make_model(bench, case, i)
            jsonschema.validate(doc, schema)
            doc["x-descriptors"] = descriptors(doc, {"benchmark": bench["name"], "case": case["id"],
                                                     "seed": [bench["seed"], i]})
            doc["x-benchmark-kind"] = bench.get("kind", "accuracy")
            if "tiers" in case:
                doc["x-tiers"] = case["tiers"]
            ref = gpy_adapter.reference(doc, Xnew)
            ref.update(oracle="GPy", oracle_features=gpy_adapter.FEATURES, oracle_jitter=gpy_adapter.oracle_jitter(),
                       tolerance=bench["tolerance"])
            if bench.get("kind") == "gradient":
                ref["gradient"], ref["gradient_fd_maxrel"] = oracle_gradient(doc, Xnew)
            doc["x-reference"] = ref
            p = out / ("%s__%s.yaml" % (bench["name"], case["id"]))
            dump(doc, p); to_json_twin(p)
            print("generated", p.stem)


def hardware():
    """What the timings ran on. numpy_blas is the BLAS of this interpreter, not necessarily of the runner."""
    blas = None
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    except Exception:
        pass
    return {"machine": platform.machine(), "processor": platform.processor(), "system": platform.platform(),
            "logical_cpus": os.cpu_count(), "numpy_blas": blas, "dtype": "float64"}


TIMED = ("timing", "latent_timing")
DEFAULT_OPS = ["log_likelihood", "predict"]


class TimingCases:
    """The timing cases of a tier for one framework, shared by `benchmarks time` and `pair` (CIP-0011)."""

    def __init__(self, fw, data, tier):
        self.framework = F.load_frameworks()[fw]
        self.runner = self.framework["runners"][0]
        self.data = pathlib.Path(data).resolve()
        self.specs = {b["name"]: b for b in benchmarks() if b.get("kind") in TIMED}
        docs = {p.stem: load(p) for p in sorted(self.data.glob("*.yaml"))}
        self.docs = {n: d for n, d in docs.items() if d.get("x-benchmark-kind") in TIMED
                     and (tier == "scheduled" or tier in d.get("x-tiers", ["scheduled"]))}

    def why_not(self, n):
        why = F.missing(self.framework["_caps"], self.docs[n])
        kind = self.docs[n]["x-benchmark-kind"]
        if not why and kind in LATENT_KINDS:
            why = latent_gate(self.framework, kind)
        return why

    def tasks(self, n, repeats=None):
        """{operation: task}. The first is the evaluation every framework is timed on: `evaluate` (log likelihood
        and prediction) or `bound`. `gradient` is timed as a task of its own, if the benchmark lists it and the
        framework declares it, so its cold call and warm-up are its own too."""
        spec = self.specs[n.split("__")[0]]
        latent = self.docs[n]["x-benchmark-kind"] == "latent_timing"
        timing = dict(spec["timing"], **({"repeats": repeats} if repeats else {}))
        task = {"name": n, "golden": str(self.data / (n + ".json")), "timing": timing}
        out = {"bound": dict(task, operations=["bound"])} if latent else {"evaluate": task}
        if "gradient" in spec.get("operations", []) and "gradient" in self.framework.get("operations", []):
            out["gradient"] = dict(task, name=n + "__gradient", operations=["gradient"])
        return out

    def record(self, n):
        d = self.docs[n]; bname, cid = n.split("__")
        latent = d["x-benchmark-kind"] == "latent_timing"
        return {"benchmark": bname, "case": cid, "name": n, "n": d["x-descriptors"]["n"],
                "input_dim": d["latent"]["dim"] if latent else d["input_dim"], "approximation": d["approximation"],
                "inducing": len(d["inducing_inputs"]) if "inducing_inputs" in d else None}


def main_value(g):
    """(name, value) of the scalar a timed evaluation is checked on."""
    return ("bound_without_kl", g["bound"]["bound_without_kl"]) if "bound" in g else ("log_likelihood", g["log_likelihood"])


def timing(fw, data, tier, threads, json_out):
    """Time every timing case the framework can run. Never fails the build on speed; a case that
    errors is recorded as an error, and the exit code is 0 unless the runner could not start."""
    cases = TimingCases(fw, data, tier); rn = cases.runner
    extra, runtime, t0 = {}, {}, time.time()
    tasks = {n: cases.tasks(n) for n in cases.docs if not cases.why_not(n)}
    batch = [t for ops in tasks.values() for t in ops.values()]
    raw = launch(fw, rn, batch, extra, threads=1 if threads == "1" else None, runtime=runtime) if batch else {}
    results = []
    for n, d in cases.docs.items():
        rec = cases.record(n)
        why = cases.why_not(n)
        if why:
            rec.update(status="skipped", reason=str(why))
        else:
            first, *rest = tasks[n]
            g = raw[tasks[n][first]["name"]]
            if "refused" in g:
                rec.update(status="refused", reason=g["refused"])
            elif "error" in g:
                rec.update(status="error", reason=g["error"][:200])
            else:
                ref = _bench_ref(d)
                key, value = main_value(g)
                dev = float(abs(value - ref[key]))
                rec.update(status="timed", **g["timing"], ll_deviation=dev, sane=dev <= ref["tolerance"][key])
                rec["timing_by_operation"] = {first: g["timing"]}
                for op in rest:
                    o = raw[tasks[n][op]["name"]]
                    rec["timing_by_operation"][op] = o.get("timing") or {
                        "reason": (o.get("refused") or o.get("error") or "the runner does not time this operation")[:200]}
        results.append(rec)
        print("%-34s %-8s %s" % (n, rec["status"], ("median %.4gs cold %.4gs%s%s" % (
              rec["seconds_median"], rec["seconds_cold"],
              "".join("  %s %.4gs" % (op, t["seconds_median"]) for op, t in list(rec["timing_by_operation"].items())[1:]
                      if "seconds_median" in t), "" if rec["sane"] else "  LL DISAGREES"))
              if rec["status"] == "timed" else rec.get("reason", "")[:70]))
    doc = {"timing_run": True, "benchmark_framework": fw, "tier": tier, "threads": threads,
           "thread_env": THREAD_VARS if threads == "1" else None, "hardware": hardware(), "runner_blas": runtime.get("blas"),
           "python": platform.python_version(), "versions": {**versions(rn), **extra},
           "seconds": round(time.time() - t0, 2), "results": results}
    if json_out:
        pathlib.Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(json_out).write_text(json.dumps(doc, indent=2) + "\n")


def _bench_ref(doc, profile=None):
    """Resolve a benchmark document's numeric reference record (CIP-000E dual-read)."""
    from gp_scuderia.references import is_structured_reference, select_reference, any_reference_record
    ref = doc.get("x-reference") or {}
    if not is_structured_reference(ref):
        return ref
    if profile:
        _, record, _ = select_reference(doc, profile_id=profile)
        return record
    return any_reference_record(doc)


def run(fw, data, mode, json_out, tier="pr", profile=None):
    framework = F.load_frameworks()[fw]
    rn = framework["runners"][0]
    data = pathlib.Path(data).resolve()
    names = sorted(p.stem for p in data.glob("*.yaml"))
    docs = {n: load(data / (n + ".yaml")) for n in names}
    names = [n for n in names if golden_in_tier(docs[n], tier)]
    oracle_features = set()      # what the GPy that wrote these goldens could be told (same for every golden)
    for d in docs.values():
        ref = _bench_ref(d, profile)
        oracle = ref.get("oracle") if isinstance(ref.get("oracle"), dict) else {}
        oracle_features |= set(ref.get("oracle_features", []) or oracle.get("features", []))
    known = known_reasons(benchmarks(), oracle_features)
    names = [n for n in names if docs[n].get("x-benchmark-kind") not in ("timing", "latent_timing")]
    def gradient_kind(n):
        return docs[n].get("x-benchmark-kind") == "gradient"

    def skip_reason(n):
        why = F.missing(framework["_caps"], docs[n])
        if not why and gradient_kind(n) and "gradient" not in framework.get("operations", []):
            why = ["the framework file declares no gradient operation"]
        kind = docs[n].get("x-benchmark-kind")
        if not why and kind in LATENT_KINDS:
            why = latent_gate(framework, kind)
        if not why and model_gaps(framework, docs[n]):
            why = ["the framework file declares no models %s" % model_gaps(framework, docs[n])]
        return why
    runnable = [n for n in names if not skip_reason(n)]
    extra = {}
    t0 = time.time()
    raw = launch(fw, rn, [dict({"name": n, "golden": str(data / (n + ".json"))},
                               **({"operations": ["gradient"]} if gradient_kind(n) else
                                  {"operations": [LATENT_KINDS[docs[n]["x-benchmark-kind"]]]} if docs[n].get("x-benchmark-kind") in LATENT_KINDS else {})) for n in runnable], extra) if runnable else {}
    results, bad = [], 0
    for n in names:
        ref = _bench_ref(docs[n], profile); tol = ref["tolerance"]
        rec = {"benchmark": n.split("__")[0], "case": n.split("__")[1], "name": n,
               "kind": docs[n].get("x-benchmark-kind", "accuracy"),
               "reference_profile": profile}
        why = skip_reason(n)
        if why:
            rec.update(status="skipped", reason=str(why), ok=True)
        else:
            g = raw[n]
            if "refused" in g:
                rec.update(status="refused", reason=g["refused"])
            elif "error" in g:
                rec.update(status="error", reason=g["error"])
            elif docs[n].get("x-benchmark-kind") == "latent_gradient":
                worst, why_not = gradient_deviation(g["gradient"], ref["gradient"], tol["gradient"])
                rec.update(deviation={"gradient": worst}, tolerance={"gradient": 1.0},
                           status="match" if worst <= 1.0 else "mismatch")
                if why_not:
                    rec["detail"] = why_not
            elif docs[n].get("x-benchmark-kind") in LATENT_KINDS:
                dev, why_not = latent_deviation(docs[n]["x-benchmark-kind"], g, ref)
                tl = {k: tol.get(k, tol.get("psi")) for k in dev}
                rec.update(deviation=dev, tolerance=tl, status="match" if all(dev[k] <= tl[k] for k in dev) else "mismatch")
                if why_not:
                    rec["detail"] = why_not
            elif gradient_kind(n):
                worst, why_not = gradient_deviation(g["gradient"], ref["gradient"], tol["gradient"])
                rec.update(deviation={"gradient": worst}, tolerance={"gradient": 1.0},
                           status="match" if worst <= 1.0 else "mismatch")
                if why_not:
                    rec["detail"] = why_not
            else:
                dev = {"log_likelihood": float(abs(_numbers(g["log_likelihood"]) - ref["log_likelihood"])),
                       "mean": float(np.abs(_numbers(g["mean"]) - ref["mean"]).max()),
                       "var": float(np.abs(_numbers(g["var"]) - ref["var"]).max())}
                rec.update(deviation=dev, tolerance={k: tol[k] for k in dev},
                           status="match" if all(dev[k] <= tol[k] for k in dev) else "mismatch")
            apply_known(rec, known.get((fw, n)))
        bad += not rec["ok"]
        results.append(rec)
        dev = rec.get("deviation")
        print("%-5s %-34s %-8s %s" % ("ok" if rec["ok"] else "FAIL", n, rec["status"],
              ("max dev/tol = %.2g" % np.max([dev[k] / rec["tolerance"][k] for k in dev])) if dev else rec.get("reason", "")[:80]))
    sparse = {}
    for b in benchmarks():
        if "properties" not in b or not bench_in_tier(b, tier):
            continue
        lls = {}
        for r_ in results:
            if r_["benchmark"] == b["name"]:
                g = raw.get(r_["name"])
                # None: the case was not run, or was refused or failed. A null from the runner is NaN instead.
                lls[r_["case"]] = float(_numbers(g["log_likelihood"])) if g and "log_likelihood" in g else None
        recs, table = check_properties(b, lls)
        for r_ in recs:
            k = known.get((fw, r_["name"]))
            if k and r_["status"] != "skipped":
                apply_known(r_, k)
            bad += not r_["ok"]
            print("%-5s %-34s %-8s %s" % ("ok" if r_["ok"] else "FAIL", r_["name"], r_["status"], r_["reason"][:80]))
        results.extend(recs); sparse[b["name"]] = table
    doc = {"benchmark_run": True, "framework": None, "benchmark_framework": fw, "mode": mode,
           "python": platform.python_version(), "versions": {**versions(rn), **extra},
           "seconds": round(time.time() - t0, 2), "results": results, "sparse": sparse}
    del doc["framework"]
    if json_out:
        pathlib.Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(json_out).write_text(json.dumps(doc, indent=2) + "\n")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--out", required=True); g.add_argument("--tier", choices=TIERS)
    t = sub.add_parser("time"); t.add_argument("framework"); t.add_argument("--data", required=True)
    t.add_argument("--tier", default="pr", choices=["pr", "scheduled"])
    t.add_argument("--threads", default="all", choices=["1", "all"]); t.add_argument("--json")
    r = sub.add_parser("run"); r.add_argument("framework"); r.add_argument("--data", required=True)
    r.add_argument("--mode", default="pinned"); r.add_argument("--json")
    r.add_argument("--tier", default="pr", choices=TIERS, help="deep goldens are run only with --tier deep")
    r.add_argument("--profile", help="reference profile id for structured x-reference (CIP-000E)")
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(a.out, a.tier)
    elif a.cmd == "time":
        timing(a.framework, a.data, a.tier, a.threads, a.json)
    else:
        run(a.framework, a.data, a.mode, a.json, a.tier, getattr(a, "profile", None))


if __name__ == "__main__":
    main()
