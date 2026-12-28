"""Check that the sparse property checks can fail (CIP-0005).

Numpy implementations of the exact, DTCVar and trace-dropped DTC log likelihoods on a small
problem, fed through check_properties. The correct DTCVar must pass; DTC without its trace term,
the bug the lower-bound check exists to catch, must fail; a DTCVar that falls as the inducing set
grows must fail the monotonicity check.

Also checks the model type written for sparse and exact cases, and the rules for `known` entries:
only a mismatch can be known, an entry applies only to the oracles it names, and no entry excuses a
result that is not finite. The last is also checked through `run`, with a stub in place of a framework.
"""
import contextlib, io, json, pathlib, sys, tempfile
import numpy as np, yaml

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts")); sys.path.insert(0, str(root / "python"))
import benchmarks as B
from benchmarks import apply_known, benchmarks, check_properties, known_reasons, make_model, _stationary_K

bench = yaml.safe_load((root / "benchmarks" / "sparse_properties.yaml").read_text())
bench["properties"]["sizes"] = [2, 4, 8, 16]
rng = np.random.default_rng(0)
n, s2 = 60, 0.3
X = rng.uniform(-3, 3, (n, 1)); Y = np.sin(X) + 0.3 * rng.standard_normal((n, 1))
kern = {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0}
perm = rng.permutation(n)


def gauss(C):
    L = np.linalg.cholesky(C); a = np.linalg.solve(L, Y)
    return -0.5 * (a ** 2).sum() - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi)


def sparse(m, trace):
    Z = X[perm[:m]]
    K = _stationary_K(kern, np.vstack([Z, X])); Kuu, Kuf = K[:m, :m] + 1e-8 * np.eye(m), K[:m, m:]
    Q = Kuf.T @ np.linalg.solve(Kuu, Kuf)
    ll = gauss(Q + s2 * np.eye(n))
    return ll - 0.5 * (n - np.trace(Q)) / s2 if trace else ll


exact = gauss(_stationary_K(kern, X) + s2 * np.eye(n))
sizes = bench["properties"]["sizes"]
good = {"exact": exact, **{"dtcvar_%d" % m: sparse(m, True) for m in sizes}}
dtc = {"exact": exact, **{"dtcvar_%d" % m: sparse(m, False) for m in sizes}}
fall = dict(good); fall["dtcvar_16"] = good["dtcvar_8"] - 1.0

bad = 0
def expect(label, lls, bound, mono):
    global bad
    recs, _ = check_properties(bench, lls)
    got = {r["case"]: r["status"] for r in recs}
    ok = got["dtcvar_lower_bound"] == bound and got["dtcvar_monotone_in_M"] == mono
    print(("ok   " if ok else "FAIL ") + label, got); bad += not ok

expect("correct DTCVar passes both", good, "match", "match")
expect("DTC with the trace term dropped fails the bound", dtc, "mismatch", "match" if all(dtc["dtcvar_%d" % b] >= dtc["dtcvar_%d" % a] for a, b in zip(sizes, sizes[1:])) else "mismatch")
expect("DTCVar that falls with M fails monotonicity", fall, "match", "mismatch")
expect("missing exact case is skipped, not passed", {k: v for k, v in good.items() if k != "exact"}, "skipped", "match")
nan = float("nan")
expect("a NaN exact value fails the bound", {**good, "exact": nan}, "mismatch", "match")
expect("a NaN DTCVar value fails both", {**good, "dtcvar_8": nan}, "mismatch", "mismatch")
expect("an infinite DTCVar value fails both", {**good, "dtcvar_2": -float("inf")}, "mismatch", "mismatch")


def check(label, ok):
    global bad
    print(("ok   " if ok else "FAIL ") + label); bad += not ok


# The generator labels a model by its approximation (registry/types.yaml).
small = {"name": "t", "seed": 0, "base": {"n": 8, "input_dim": 1, "kernel": kern}}
want = {"ftc": "models.gp_regression", "dtcvar": "models.sparse_gp_regression", "fitc": "models.sparse_gp_regression"}
for shared in (False, True):
    got = {a: make_model({**small, "shared_data": shared}, {"id": "c", "approximation": a, "inducing": 0 if a == "ftc" else 3}, 0)[0]["type"]
           for a in want}
    check("model types follow the approximation (shared_data %s)" % shared, got == want)

entries = [{"name": "b", "known": {"fw": {"always": "x", "old": {"why": "x", "fixed_by": "kuu_jitter"},
                                          "new": {"why": "x", "introduced_by": "kuu_jitter"}}}}]
check("fixed_by applies only without the oracle feature", {c for _, c in known_reasons(entries, set())} == {"b__always", "b__old"})
check("introduced_by applies only with it", {c for _, c in known_reasons(entries, {"kuu_jitter"})} == {"b__always", "b__new"})


def settle(status, reason):
    rec = {"status": status}
    apply_known(rec, reason)
    return rec["status"], rec["ok"]


check("a known mismatch passes", settle("mismatch", "x") == ("known", True))
check("an unlisted mismatch fails", settle("mismatch", None) == ("mismatch", False))
check("a known refusal or error still fails", all(settle(s, r) == (s, False) for s in ("refused", "error") for r in ("x", "intermittent: x")))
check("a known case that matches fails, so its entry is removed", settle("match", "x") == ("match", False))
check("an intermittent case may match or not", settle("match", "intermittent: x") == ("match", True) and settle("mismatch", "intermittent: x") == ("known", True))

# No entry covers a result that is not finite: `known` explains a difference between two numbers.
inf = float("inf")


def settle_deviation(dev, reason):
    rec = {"status": "mismatch", "deviation": dev}
    apply_known(rec, reason)
    return rec


for label, value in (("NaN", nan), ("infinite", inf)):
    recs = [settle_deviation({"log_likelihood": 0.1, "mean": value, "var": 0.1}, r) for r in ("x", "intermittent: x")]
    check("a known case whose deviation is %s fails, and the reason names it" % label,
          all((r["status"], r["ok"]) == ("mismatch", False) and "mean" in r["reason"] for r in recs))
check("a known case with a large finite deviation passes",
      settle_deviation({"log_likelihood": 1e6, "mean": 0.1}, "x")["status"] == "known")


def run_stub(change=None, known=("dtcvar_4", "dtcvar_8", "fitc_4", "dtcvar_monotone_in_M")):
    """`benchmarks run` on small cases. The stub framework returns the reference, except that every known
    case is off by 0.01, enough to break monotonicity too; `change` edits its results. Returns
    (exit code, {case: record})."""
    spec = {"name": "stub", "seed": 0, "shared_data": True, "tolerance": {"log_likelihood": 1e-4, "mean": 1e-5, "var": 1e-5},
            "base": {"n": 8, "input_dim": 1, "kernel": kern}, "properties": {"exact": "exact", "sizes": [2, 4, 8]},
            "cases": [], "known": {"gpy": {c: "a convention" for c in known}}}
    ll = {"exact": -10.0, "dtcvar_2": -12.0, "dtcvar_4": -11.0, "dtcvar_8": -11.0, "fitc_4": -9.0}
    out = {c: {"log_likelihood": v, "mean": [[0.0]], "var": [[1.0]]} for c, v in ll.items()}
    for c, d in (("dtcvar_4", 0.01), ("dtcvar_8", -0.01), ("fitc_4", 0.01)):
        out[c]["log_likelihood"] += d
    if change:
        change(out)
    saved = B.benchmarks, B.launch
    with tempfile.TemporaryDirectory() as tmp:
        for c, v in ll.items():
            a = c.split("_")[0]
            doc, _ = make_model(spec, {"id": c, "approximation": "ftc" if a == "exact" else a,
                                       "inducing": 0 if a == "exact" else int(c.split("_")[1])}, 0)
            doc["x-reference"] = {"oracle": "stub", "log_likelihood": v, "mean": [[0.0]], "var": [[1.0]], "tolerance": spec["tolerance"]}
            (pathlib.Path(tmp) / ("stub__%s.yaml" % c)).write_text(yaml.safe_dump(doc))
        js = pathlib.Path(tmp) / "out" / "r.json"
        # through JSON, as a runner's result file is
        B.benchmarks, B.launch = lambda: [spec], lambda *a, **k: json.loads(json.dumps({"stub__" + c: r for c, r in out.items()}))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                B.run("gpy", tmp, "pinned", js)
        except SystemExit as e:
            return e.code, {r["case"]: r for r in json.loads(js.read_text())["results"]}
        except TypeError as e:
            return "crashed: %s" % e, {}
        finally:
            B.benchmarks, B.launch = saved


def plant(case, key, value):
    def change(out):
        out[case][key] = value
    return change


code, got = run_stub()
check("run passes genuine known differences, in cases and properties",
      code == 0 and all(got[c]["status"] == "known" for c in ("dtcvar_4", "dtcvar_8", "fitc_4", "dtcvar_monotone_in_M")))
code, _ = run_stub(known=())
check("run fails the same differences when they are not listed", code == 1)
# None is JSON null, which is how jsonencode in Octave writes NaN; jsonlite in R writes the string.
for label, value in (("NaN", nan), ("infinite", -inf), ("null", None), ('"NaN"', "NaN")):
    code, got = run_stub(plant("dtcvar_8", "log_likelihood", value))
    check("run fails a known case whose log likelihood is %s, and its known property" % label,
          code == 1 and not got["dtcvar_8"]["ok"] and not got["dtcvar_monotone_in_M"]["ok"])
    code, got = run_stub(plant("fitc_4", "var", [[value]]))
    check("run fails a known case whose variance is %s" % label,
          code == 1 and not got["fitc_4"]["ok"] and got["dtcvar_monotone_in_M"]["ok"])


def fall_then_nan(out):
    out["dtcvar_4"]["log_likelihood"] = -13.0
    out["dtcvar_8"]["log_likelihood"] = nan


code, got = run_stub(fall_then_nan)
check("a NaN after a finite violation still fails the known property", code == 1 and not got["dtcvar_monotone_in_M"]["ok"])


def refuse(out):
    out["dtcvar_4"] = out["dtcvar_8"] = {"refused": "not supported"}


code, got = run_stub(refuse)
check("a case that returned nothing fails itself, and its property is skipped, not failed",
      code == 1 and got["dtcvar_8"]["status"] == "refused" and got["dtcvar_monotone_in_M"]["status"] == "skipped"
      and got["dtcvar_monotone_in_M"]["ok"])

# Every known entry names a case or property that exists, so a misspelt one cannot sit unnoticed.
stray = [(b["name"], f, c) for b in benchmarks() for f, cs in (b.get("known") or {}).items() for c in cs
         if c not in {k["id"] for k in b["cases"]} | ({"dtcvar_lower_bound", "dtcvar_monotone_in_M"} if "properties" in b else set())]
check("known entries name existing cases %s" % (stray or ""), not stray)
sys.exit(1 if bad else 0)
