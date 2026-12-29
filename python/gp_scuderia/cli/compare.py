"""Compare one framework against every golden's x-reference and record the result.

Usage: python scripts/compare.py <framework> [--json out.json] [--mode pinned|latest]
                                         [--against <profile>]

where <framework> is any frameworks/<name>.yaml.

Frameworks are run through the process-level JSON contract (python -m gp_scuderia.run, or the
Octave scripts): see schemas/task.schema.json and schemas/result.schema.json.

Each golden gets a status: match (within the golden's tolerance), mismatch, refused
(the adapter raised UnsupportedByFramework) or error. The registry's
expected outcome is derived from the golden's features and the framework file's declared
capabilities (scripts/frameworks.py); any other outcome is reported as unexpected and makes
the exit code non-zero.

Where the reference stores a gradient, frameworks that declare the `gradient` operation are checked
on it too. Latent-variable goldens (examples/latent) are checked on `bound` and `psi`, and are skipped
for frameworks that do not declare those operations (CIP-0011).

`--against <profile>` selects a structured x-reference.<profile> block (CIP-000E). When
omitted, each golden is resolved through references/default.yaml. A profile that references/ does not
declare is an error; a declared one, retired or not, skips the goldens that hold no record for it.
A run that compares no golden at all fails, whether they were skipped or refused.
"""
import argparse, json, pathlib, platform, sys, tempfile, time, traceback
import numpy as np

from .. import dump, load
from .._common import UnsupportedByFramework
from ..paths import root as _data_root
from ..references import load_profiles, select_reference, with_only_profile
from . import frameworks as F
from .benchmarks import gradient_deviation, latent_deviation, latent_gate
from .harness import launch, versions

root = _data_root()

frameworks = F.load_frameworks()

LATENT_OPS = {"bound": "latent_bound", "psi": "psi"}    # runner operation -> benchmark kind


def is_latent(doc):
    return "latent" in doc


def selected_golden(path, profile_id, directory):
    """Write the golden's JSON twin holding only the selected profile's record, and return its path.

    An adapter may read conventions such as jitter from the record, so it must not see another profile's."""
    out = directory / path.with_suffix(".json").name
    dump(with_only_profile(load(path.with_suffix(".json")), profile_id), out)
    return str(out)


def tasks_for(framework, name, doc, ref, golden):
    """The runner tasks for one golden, as {operation: task}. Each operation needs its own task."""
    if is_latent(doc):
        tasks = {op: {"name": name, "golden": golden, "operations": [op]} for op in LATENT_OPS
                 if not latent_gate(framework, LATENT_OPS[op])}
    else:
        tasks = {"value": {"name": name, "golden": golden}}
    if "gradient" in ref and "gradient" in framework.get("operations", []) and tasks:
        tasks["gradient"] = {"name": name, "golden": golden, "operations": ["gradient"]}
    return tasks


def unwrap(g):
    if "refused" in g:
        raise UnsupportedByFramework(g["refused"])
    if "error" in g:
        raise RuntimeError(g["error"])
    return g


def value_deviation(g, ref):
    """({quantity: deviation}, {quantity: limit}) for the likelihood or bound, and the predictions."""
    tol = ref["tolerance"]
    # the bound is log_likelihood, or elbo for a variational golden (CIP-0001)
    bound = "elbo" if "elbo" in ref else "log_likelihood"
    dev = {bound: abs(g[bound] - ref[bound])}
    lim = {bound: tol[bound]}
    # a golden may carry only the bound (CIP-0008 check 3: predictive is Monte Carlo, check 4)
    if "mean" in ref:
        dev["mean"] = float(np.abs(np.array(g["mean"]) - ref["mean"]).max())
        dev["var"] = float(np.abs(np.array(g["var"]) - ref["var"]).max())
        lim.update({"mean": tol["mean"], "var": tol["var"]})
    for k in ("latent_mean", "latent_var"):
        if k in ref and k in g:
            dev[k] = float(np.abs(np.array(g[k]) - ref[k]).max())
            lim[k] = tol.get(k, tol.get("mean" if k == "latent_mean" else "var"))
    return dev, lim


def elsewhere(doc, against):
    """Why a golden is not compared under --against: its reference belongs to other profiles."""
    held = [k for k in doc.get("x-reference") or {} if k not in ("Xnew", "frozen_eps")]
    return "not compared: reference is %s, not %s" % (" or ".join(held), against)


def summary(results, against):
    """Closing lines: how many goldens were compared, so that skips are not read as passes."""
    count = {s: sum(r["status"] == s for r in results) for s in ("match", "mismatch", "refused", "error", "skipped")}
    lines = ["%d goldens: %d compared (%d mismatched), %d refused, %d errors, %d not compared"
             % (len(results), count["match"] + count["mismatch"], count["mismatch"], count["refused"],
                count["error"], count["skipped"])]
    other = sum(r.get("other_profile", False) for r in results)
    if other:
        lines.append("%d not compared because their reference is not %s; omit --against to use each golden's "
                     "default profile (references/default.yaml)" % (other, against))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("framework", choices=sorted(frameworks))
    ap.add_argument("--json")
    ap.add_argument("--mode", default="local")
    ap.add_argument("--against", help="reference profile id (CIP-000E); default.yaml when omitted")
    a = ap.parse_args()
    fw = a.framework
    framework = frameworks[fw]
    rn = framework["runners"][0]
    extra = {}
    paths = [p for d in ("examples", "examples/latent", "examples/vi", "examples/deep")
             for p in sorted((root / d).glob("*.yaml"))]
    profiles, _ = load_profiles(root)
    if a.against and a.against not in profiles:     # otherwise every golden is skipped, which exits 0
        raise SystemExit("unknown profile %s (choose from %s)" % (a.against, ", ".join(sorted(profiles))))
    expected_refusals = set()
    results, unexpected = [], 0
    selected, plan = {}, {}
    tmp = tempfile.TemporaryDirectory()
    for p in paths:
        doc = load(p)
        try:
            pid, ref, _query = select_reference(doc, profile_id=a.against, golden_rel=str(p.relative_to(root)), root=root)
        except KeyError as e:
            selected[p] = (doc, None, None, e)
            continue
        selected[p] = (doc, pid, ref, None)
        plan[p] = tasks_for(framework, p.stem, doc, ref, selected_golden(p, pid, pathlib.Path(tmp.name)))
    raw = {}
    for op in ("value", "gradient", *LATENT_OPS):
        tasks = [t[op] for t in plan.values() if op in t]
        if tasks:
            raw[op] = launch(fw, rn, tasks, extra)
    tmp.cleanup()
    for p in paths:
        name = p.stem
        doc, profile_id, ref, e = selected[p]
        if e is not None:
            # --against a profile the golden does not carry: skip, not a harness failure.
            if a.against and "no x-reference entry for profile" in str(e):
                why = elsewhere(doc, a.against)
                rec = {"golden": name, "expected": "skipped", "status": "skipped", "other_profile": True,
                       "reason": why, "ok": True, "seconds": 0.0, "reference_profile": a.against}
                results.append(rec)
                print("ok    %-26s skipped  %s" % (name, why))
                continue
            rec = {"golden": name, "expected": "match", "status": "error",
                   "reason": str(e), "ok": False, "seconds": 0.0, "reference_profile": a.against}
            unexpected += 1
            results.append(rec)
            print("FAIL %-26s error    %s" % (name, e))
            continue
        ops = plan[p]
        if not ops:
            why = "the framework file declares no bound or psi operation"
            results.append({"golden": name, "expected": "skipped", "status": "skipped", "reason": why,
                            "ok": True, "seconds": 0.0, "reference_profile": profile_id})
            print("ok    %-26s skipped  %s" % (name, why))
            continue
        why = F.missing(framework["_caps"], doc)
        if why:
            expected_refusals.add(name)
        rec = {"golden": name, "expected": "refused" if why else "match",
               "reference_profile": profile_id}
        t0 = time.time()
        try:
            dev, lim = {}, {}
            if "value" in ops:
                dev, lim = value_deviation(unwrap(raw["value"][name]), ref)
            for op, kind in LATENT_OPS.items():
                if op in ops:
                    d, detail = latent_deviation(kind, unwrap(raw[op][name]), ref)
                    dev.update(d)
                    if detail:
                        rec["reason"] = detail
                    lim.update({k: ref["tolerance"].get(k, ref["tolerance"].get("psi")) for k in d})
            if "gradient" in ops:
                g = raw["gradient"][name]
                # The framework that wrote the reference must reproduce it. Another framework may refuse
                # (its gradient can cover less than its likelihood); the refusal is recorded.
                if "refused" in g and profiles[profile_id]["oracle"].get("framework") != fw:
                    rec["gradient"] = "refused: " + g["refused"]
                else:
                    # already a fraction of the tolerance, as in benchmarks.py
                    dev["gradient"], detail = gradient_deviation(unwrap(g)["gradient"], ref["gradient"],
                                                                 ref["tolerance"]["gradient"])
                    lim["gradient"] = 1.0
                    if detail:
                        rec["reason"] = detail
            rec.update(deviation=dev, tolerance={k: lim[k] for k in dev},
                       status="match" if all(dev[k] <= lim[k] for k in dev) else "mismatch")
        except UnsupportedByFramework as e:
            rec.update(status="refused", reason=str(e))
        except Exception as e:
            rec.update(status="error", reason="%s: %s" % (type(e).__name__, e),
                       trace=traceback.format_exc()[-1500:])
        rec["seconds"] = round(time.time() - t0, 3)
        rec["ok"] = rec["status"] == rec["expected"]
        unexpected += (not rec["ok"])
        results.append(rec)
        dev = rec.get("deviation")
        print("%-5s %-26s %-8s %s" % ("ok" if rec["ok"] else "FAIL", name, rec["status"],
              ("max dev/tol = %.2g (%s)%s" % (max(dev[k] / rec["tolerance"][k] for k in dev), ", ".join(dev),
                                                 "; gradient " + rec["gradient"][:60] if "gradient" in rec else ""))
              if dev else rec.get("reason", "")[:90]))
    print("\n" + summary(results, a.against))
    compared = any(r["status"] in ("match", "mismatch") for r in results)
    if not compared:
        print("FAIL nothing was compared")
    doc = {"framework": fw, "mode": a.mode, "python": platform.python_version(),
           "platform": platform.platform(), "versions": {**versions(rn), **extra},
           "against": a.against, "expected_refusals": sorted(expected_refusals), "results": results}
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.json).write_text(json.dumps(doc, indent=2) + "\n")
    sys.exit(1 if unexpected or not compared else 0)


if __name__ == "__main__":
    main()
