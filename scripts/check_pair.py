"""Check paired timing (CIP-0011) with a stand-in runner, so without any framework and without real timings.

- the interval of the median: its coverage, and what too few rounds give
- the order swaps between rounds, and drift of the machine does not move the ratio
- the verdicts and exit codes: slower, inconclusive, failed, skipped
- numbers that differ between the environments, or are NaN, fail however fast the subject is
"""
import contextlib, copy, io, pathlib, subprocess, sys, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
from gp_scuderia import dump, to_json_twin
from gp_scuderia.cli import benchmarks as B, pair as P

fails = []


def check(ok, msg):
    print("%-5s %s" % ("ok" if ok else "FAIL", msg))
    if not ok:
        fails.append(msg)


lo, hi, c = P.median_interval([5, 1, 4, 2, 3])
check((lo, hi) == (1, 5) and abs(c - 0.9375) < 1e-12, "five rounds: the range, covering the median with probability 0.9375")
lo, hi, c = P.median_interval(range(1, 12))
check((lo, hi) == (3, 9) and c >= 0.9, "eleven rounds: the third smallest to the third largest")
check(P.median_interval([1, 2, 3])[2] == 0.75, "three rounds report their lower coverage")
check(P.median_interval([2.0]) == (2.0, 2.0, 0.0), "one round has no coverage")

# timing data without a reference framework: the reference values are not used by pair
data = pathlib.Path(tempfile.mkdtemp())
for b in B.benchmarks():
    if b["name"] not in ("timing_exact", "timing_laplace", "gplvm_timing", "timing_coregionalized"):
        continue
    i, case = next((i, c) for i, c in enumerate(b["cases"]) if "pr" in c["tiers"])
    latent = b["kind"] == "latent_timing"
    doc = B.make_latent_model(b, case, i) if latent else B.make_model(b, case, i)[0]
    doc["x-descriptors"] = B.latent_descriptors(doc, {}) if latent else B.descriptors(doc)
    doc.update({"x-benchmark-kind": b["kind"], "x-tiers": case["tiers"]})
    p = data / ("%s__%s.yaml" % (b["name"], case["id"])); dump(doc, p); to_json_twin(p)
P.probe = lambda python, packages: {"python": "3", "versions": {}, "gp_scuderia_source": "same"}


class Runner:
    """Stands in for harness.launch. Each launch makes the machine `drift` times slower than the one before."""
    def __init__(self, slow=1.0, drift=1.0, noise=None, edit=None):
        self.slow, self.drift, self.noise, self.edit = slow, drift, noise, edit
        self.calls, self.speed = [], 1.0

    def __call__(self, fw, rn, tasks, extra, threads=None, python=None, runtime=None):
        side = pathlib.Path(python).name
        self.calls.append((tasks[0]["name"], side)); out = {}
        for t in tasks:
            s = self.speed * (self.slow if side == "subject" else 1.0)
            if self.noise and side == "subject":
                s *= self.noise[sum(c == (tasks[0]["name"], side) for c in self.calls) - 1]
            op = (t.get("operations") or ["evaluate"])[0]
            r = {"evaluate": {"log_likelihood": -1.0, "mean": [0.0], "var": [1.0]},
                 "gradient": {"gradient": {"kernel.variance": 2.0}},
                 "bound": {"bound": {"bound_without_kl": -3.0, "kl": 1.0}}}[op]
            r = dict(copy.deepcopy(r), timing={"seconds_cold": 2 * s, "seconds_median": s, "seconds_iqr": 0.0, "repeats": 5})
            if self.edit and side == "subject":
                r = self.edit(op, r)
            out[t["name"]] = r
        self.speed *= self.drift
        return out


def go(runner, **kw):
    with contextlib.redirect_stderr(io.StringIO()):       # progress and load warnings
        doc = P.pair("gpy", "/env/base", "/env/subject", data, run=runner, **kw)
    return doc, {(r["benchmark"], r["operation"]): r for r in doc["results"]}, P.exit_code(doc["results"])


r = Runner(); doc, res, code = go(r)
check(set(res) == {("timing_exact", "evaluate"), ("timing_exact", "gradient"), ("timing_laplace", "evaluate"),
                   ("timing_coregionalized", "evaluate"), ("gplvm_timing", "bound"), ("gplvm_timing", "gradient")},
      "gradient is timed where the benchmark lists it: %s" % sorted(res))
check(code == 0 and all(x["ratio"] == 1.0 and x["verdict"] == "reported" for x in res.values()), "equal speeds give a ratio of 1")
order = [s for n, s in r.calls if n.startswith("timing_laplace")]
check(order == ["base", "subject", "subject", "base", "base", "subject", "subject", "base", "base", "subject"],
      "the two environments alternate, and the order swaps each round")
check(all(a[0] == b[0] for a, b in zip(r.calls[::2], r.calls[1::2])), "a case's two runs are next to each other")
_, res, _ = go(Runner(drift=1.01), rounds=6)
worst = max(abs(x["ratio"] - 1) for x in res.values())
check(worst < 1e-3, "a machine that gets 1%% slower at every launch moves the median ratio by %.1g" % worst)
_, res, code = go(Runner(slow=1.5))
check(code == 0 and res["timing_exact", "evaluate"]["ratio"] == 1.5, "without --fail-over a slower subject is only reported")
_, res, code = go(Runner(slow=1.5), limits=[("*", 1.25)])
check(code == 1 and all(x["verdict"] == "slower" for x in res.values()), "with --fail-over 1.25, 1.5 times slower fails")
_, res, code = go(Runner(slow=1.2), limits=[("*", 1.25)])
check(code == 0 and all(x["verdict"] == "ok" for x in res.values()), "1.2 times slower is within 1.25")
_, res, code = go(Runner(noise=[0.9, 1.4, 1.4, 1.5, 1.3]), limits=[("*", 1.25)])
check(code == 3 and all(x["verdict"] == "inconclusive" for x in res.values()), "a noisy excess is inconclusive and exits 3, not 0")
_, res, code = go(Runner(slow=1.5), limits=[("*", 1.25), ("timing_*", 2.0)])
check(code == 1 and {b for (b, _), x in res.items() if x["verdict"] == "slower"} == {"gplvm_timing"}, "a limit with a pattern applies to its cases only")
try:
    go(Runner(), limits=[("no_such__*", 2.0)]); check(False, "a limit that matches no case is refused")
except SystemExit as e:
    check("matches no case" in str(e), "a limit that matches no case is refused")


def edited(op_, key, value):
    def f(op, r):
        if op == op_:
            (r if key in r else r[op])[key] = value
        return r
    return f


for op, key, value, what in (("evaluate", "log_likelihood", 5.0, "a different log likelihood"),
                             ("evaluate", "mean", [float("nan")], "a NaN prediction"),
                             ("evaluate", "var", [1.0, 1.0], "a prediction of another shape"),
                             ("gradient", "kernel.variance", 3.0, "a different gradient"),
                             ("bound", "bound_without_kl", float("nan"), "a NaN bound")):
    _, res, code = go(Runner(slow=0.1, edit=edited(op, key, value)))
    hit = {o for (_, o), x in res.items() if x["verdict"] == "failed"}
    check(code == 1 and hit == {op}, "%s fails, though the subject is faster" % what)
_, res, code = go(Runner(edit=lambda op, r: {"error": "boom"} if op == "bound" else r))
check(code == 1 and "subject" in res["gplvm_timing", "bound"]["reason"], "a runner error fails and names the environment")
_, res, code = go(Runner(edit=lambda op, r: {"refused": "no"} if op == "gradient" else r))
check(code == 1, "a refusal by one environment only fails")
both = Runner(); inner = both.__call__
_, res, code = go(lambda *a, **k: {n: {"refused": "no"} for n in inner(*a, **k)})
check(code == 1 and all(x["verdict"] == "skipped" for x in res.values()), "a run that timed nothing fails")
_, res, code = go(Runner(), pattern="timing_laplace__*")
check(set(res) == {("timing_laplace", "evaluate")}, "--case selects cases")
P.probe = lambda python, packages: {"python": "3", "versions": {}, "gp_scuderia_source": python}
try:
    go(Runner()); check(False, "different gp-scuderia versions are refused")
except SystemExit as e:
    check("different versions" in str(e), "different gp-scuderia versions are refused")
cmd = [sys.executable, str(root / "scripts/pair.py"), "gpy", "--base", "x", "--subject", "x", "--data", str(data)]
p = subprocess.run(cmd + ["--fail-over", "1.25", "--rounds", "4"], capture_output=True, text=True)
check(p.returncode == 2 and "at least 5 rounds" in p.stderr, "a gate with fewer than 5 rounds is refused")
bad = [subprocess.run(cmd + ["--fail-over", x], capture_output=True, text=True).returncode for x in ("nan", "0.5", "x*=inf", "x")]
check(bad == [2] * 4, "a limit that is NaN, below 1, infinite or not a number is refused")
sys.exit(1 if fails else 0)
