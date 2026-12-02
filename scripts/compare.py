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

`--against <profile>` selects a structured x-reference.<profile> block (CIP-000E). When
omitted, each golden is resolved through references/default.yaml.
"""
import argparse, importlib.metadata as md, json, pathlib, platform, sys, time, traceback
import numpy as np
import yaml

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
from gp_scuderia import load
from gp_scuderia._common import UnsupportedByFramework
from gp_scuderia.references import select_reference
sys.path.insert(0, str(root / "scripts"))
import frameworks as F
from harness import launch, versions

frameworks = F.load_frameworks()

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
    paths = sorted((root / "examples").glob("*.yaml")) + sorted((root / "examples/vi").glob("*.yaml")) \
        + sorted((root / "examples/deep").glob("*.yaml"))
    tasks = [{"name": p.stem, "golden": str(p.with_suffix(".json"))} for p in paths]
    raw = launch(fw, rn, tasks, extra)
    expected_refusals = set()
    results, unexpected = [], 0
    for p in paths:
        name = p.stem
        rel = str(p.relative_to(root))
        doc = load(p)
        try:
            profile_id, ref, _query = select_reference(doc, profile_id=a.against, golden_rel=rel, root=root)
        except KeyError as e:
            # --against a profile the golden does not carry: skip, not a harness failure.
            if a.against and ("no x-reference entry for profile" in str(e) or "undeclared" in str(e)):
                rec = {"golden": name, "expected": "skipped", "status": "skipped",
                       "reason": str(e), "ok": True, "seconds": 0.0, "reference_profile": a.against}
                results.append(rec)
                print("ok    %-26s skipped  %s" % (name, e))
                continue
            rec = {"golden": name, "expected": "match", "status": "error",
                   "reason": str(e), "ok": False, "seconds": 0.0, "reference_profile": a.against}
            unexpected += 1
            results.append(rec)
            print("FAIL %-26s error    %s" % (name, e))
            continue
        tol = ref["tolerance"]
        why = F.missing(framework["_caps"], doc)
        if why:
            expected_refusals.add(name)
        rec = {"golden": name, "expected": "refused" if why else "match",
               "reference_profile": profile_id}
        t0 = time.time()
        try:
            g = raw[name]
            if "refused" in g:
                raise UnsupportedByFramework(g["refused"])
            if "error" in g:
                raise RuntimeError(g["error"])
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
              ("max dev/tol = %.2g" % max(dev[k] / rec["tolerance"][k] for k in dev)) if dev else rec.get("reason", "")[:90]))
    doc = {"framework": fw, "mode": a.mode, "python": platform.python_version(),
           "platform": platform.platform(), "versions": {**versions(rn), **extra},
           "against": a.against, "expected_refusals": sorted(expected_refusals), "results": results}
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.json).write_text(json.dumps(doc, indent=2) + "\n")
    sys.exit(1 if unexpected else 0)


if __name__ == "__main__":
    main()
