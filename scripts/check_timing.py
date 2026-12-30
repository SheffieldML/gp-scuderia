"""Check the timing machinery (CIP-0005) without any framework.

- grid and tier expansion: counts, unique ids, the pr tier is a subset and scheduled is everything
- the in-runner timer: the call count (one cold, warmup, repeats), and a stub of known duration is timed within bounds
- the schemas: timing is optional (v1 files still validate), a timed result validates, bad repeats are rejected
"""
import json, pathlib, sys, tempfile, time
import yaml, jsonschema

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts")); sys.path.insert(0, str(root / "python"))
from benchmarks import expand_grid
from gp_scuderia import run as runner

fails = []


def check(ok, msg):
    print("%-5s %s" % ("ok" if ok else "FAIL", msg))
    if not ok:
        fails.append(msg)


b = expand_grid(yaml.safe_load((root / "benchmarks" / "timing_exact.yaml").read_text()))
ids = [c["id"] for c in b["cases"]]
check(len(ids) == 14 and len(set(ids)) == 14, "timing_exact expands to 14 unique cases (7 sizes x 2 dimensions)")
pr = [c["id"] for c in b["cases"] if "pr" in c["tiers"]]
check(sorted(pr) == ["n100_d2", "n1600_d2", "n400_d2"], "pr tier keeps the listed sizes in d=2 only: %s" % pr)
check(all("scheduled" in c["tiers"] for c in b["cases"]), "the scheduled tier is everything")
s = expand_grid(yaml.safe_load((root / "benchmarks" / "timing_sparse.yaml").read_text()))
check(len(s["cases"]) == 12 and {c["approximation"] for c in s["cases"]} == {"dtcvar", "fitc"}, "timing_sparse expands over n, M and approximation")

calls = []
def stub(doc, Xnew):
    calls.append(time.perf_counter()); time.sleep(0.02)
    return {"log_likelihood": -1.0, "mean": [0.0], "var": [1.0]}

tmp = pathlib.Path(tempfile.mkdtemp()); g = tmp / "g.json"
g.write_text(json.dumps({"x-reference": {"Xnew": [[0.0]]}}))
out = runner.run_tasks(stub, [{"name": "t", "golden": str(g), "timing": {"repeats": 5, "warmup": 1}},
                              {"name": "u", "golden": str(g)}])
tm = out["t"]["timing"]
check(len(calls) == 7 + 1, "one cold + 1 warmup + 5 timed calls, and one untimed task call (got %d)" % len(calls))
check(0.02 <= tm["seconds_median"] < 0.2 and tm["seconds_cold"] >= 0.02 and tm["repeats"] == 5 and tm["seconds_iqr"] >= 0,
      "stub of 20 ms is timed as %.4g s (cold %.4g s)" % (tm["seconds_median"], tm["seconds_cold"]))
check("timing" not in out["u"], "a task without timing carries no timing")

task = json.loads((root / "schemas" / "task.schema.json").read_text())
res = json.loads((root / "schemas" / "result.schema.json").read_text())
jsonschema.validate({"schema": "gp-scuderia-task/1", "tasks": [{"name": "a", "golden": "g.json"}]}, task)
jsonschema.validate({"schema": "gp-scuderia-task/1", "tasks": [{"name": "a", "golden": "g.json", "timing": {"repeats": 3}}]}, task)
try:
    jsonschema.validate({"schema": "gp-scuderia-task/1", "tasks": [{"name": "a", "golden": "g.json", "timing": {"repeats": 0}}]}, task)
    check(False, "repeats 0 is rejected")
except jsonschema.ValidationError:
    check(True, "v1 task files validate; a timed task validates; repeats 0 is rejected")
jsonschema.validate({"schema": "gp-scuderia-result/1", "results": out}, res)
check(True, "a timed result validates against the result schema")

# gradient and bound are timed as tasks of their own (CIP-0011)
n = {"gradient": 0, "bound": 0}
def op(name, value):
    def f(doc):
        n[name] += 1
        return value
    return f
spec = {"repeats": 5, "warmup": 1}
ops = [{"name": k, "golden": str(g), "timing": spec, "operations": [k]} for k in n]
out = runner.run_tasks(stub, ops, grad=op("gradient", {"kernel.variance": 1.0}), bound=op("bound", {"bound_without_kl": -1.0, "kl": 0.0}))
check(n == {"gradient": 7, "bound": 7} and all(out[k]["timing"]["repeats"] == 5 for k in n), "gradient and bound: one cold + 1 warmup + 5 timed calls each (got %s)" % n)
jsonschema.validate({"schema": "gp-scuderia-result/3", "results": out}, res)
try:
    jsonschema.validate({"schema": "gp-scuderia-result/3", "results": {"a": dict(out["gradient"], timing={"seconds_median": 1})}}, res)
    check(False, "an incomplete gradient timing is rejected")
except jsonschema.ValidationError:
    check(True, "timed gradient and bound results validate; an incomplete timing is rejected")

# from benchmark definition to result file, with a stand-in for the runner
import benchmarks as B
data = tmp / "data"; data.mkdir()
defs = {x["name"]: x for x in B.benchmarks()}
for name, case in (("timing_exact", "n100_d2"), ("timing_coregionalized", "n200"), ("gplvm_timing", "n100_M20")):
    x = defs[name]; i = [c["id"] for c in x["cases"]].index(case); latent = x["kind"] == "latent_timing"
    doc = B.make_latent_model(x, x["cases"][i], i) if latent else B.make_model(x, x["cases"][i], i)[0]
    doc["x-descriptors"] = B.latent_descriptors(doc, {}) if latent else B.descriptors(doc)
    doc["x-reference"] = {"log_likelihood": -1.0, "bound_without_kl": -1.0, "oracle": "stub", "tolerance": x["tolerance"]}
    doc.update({"x-benchmark-kind": x["kind"], "x-tiers": x["cases"][i]["tiers"]})
    B.dump(doc, data / ("%s__%s.yaml" % (name, case)))
    if name == "timing_coregionalized":
        idx = {row[1] for row in doc["data"]["X"]}
        check(idx == {0.0, 1.0, 2.0}, "a coregionalized case has the output index in its last column")
T = {"seconds_cold": 2.0, "seconds_median": 1.0, "seconds_iqr": 0.0, "repeats": 5}
sent = []
def launch(fw, rn, tasks, extra, threads=None, runtime=None):
    sent.extend(tasks); runtime["blas"] = {"numpy": "stub"}
    kind = lambda t: (t.get("operations") or ["evaluate"])[0]
    return {t["name"]: {"evaluate": {"log_likelihood": -1.0, "timing": T}, "bound": {"bound": {"bound_without_kl": -1.0, "kl": 0.0}, "timing": T},
                        "gradient": {"gradient": {}} if fw == "gpmat" else {"gradient": {}, "timing": dict(T, seconds_median=3.0)}}[kind(t)] for t in tasks}
B.launch = launch
def timed(fw):
    del sent[:]
    B.timing(fw, data, "pr", "all", tmp / "out.json")
    doc = json.loads((tmp / "out.json").read_text())
    return doc, {r["benchmark"]: r for r in doc["results"]}
doc, r = timed("gpy")
check(doc["runner_blas"] == {"numpy": "stub"} and r["timing_exact"]["seconds_median"] == 1.0
      and {o: t["seconds_median"] for o, t in r["timing_exact"]["timing_by_operation"].items()} == {"evaluate": 1.0, "gradient": 3.0},
      "a result keeps its top-level times and adds one per operation, and records the runner's BLAS")
check(list(r["gplvm_timing"]["timing_by_operation"]) == ["bound", "gradient"], "the GP-LVM bound and gradient are timed")
check(list(r["timing_coregionalized"]["timing_by_operation"]) == ["evaluate"], "a benchmark that lists no gradient times none")
_, r = timed("gpc")
check(not any("gradient" in t.get("operations", []) for t in sent) and r["timing_exact"]["status"] == "timed", "a framework without gradient is not asked for it")
_, r = timed("gpmat")
check("does not time" in r["timing_exact"]["timing_by_operation"]["gradient"]["reason"], "a runner that returns no gradient time says so")
sys.exit(1 if fails else 0)
