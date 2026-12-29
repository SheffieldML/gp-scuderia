"""Check that compare.py can fail (CIP-0011). No framework is needed: a stand-in runner returns each
golden's own stored numbers, and one quantity at a time is then made wrong.
"""
import contextlib, io, json, pathlib, sys, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts")); sys.path.insert(0, str(root / "python"))
import compare
from gp_scuderia import load

PROFILE = "gpy@1.16.0"
bad = 0


def check(ok, label):
    global bad
    print(("ok   " if ok else "FAIL ") + label)
    bad += not ok


def run(corrupt=None, refuse_gradient=False, framework="gpy", against=PROFILE):
    """(exit code, {golden: record}, profiles seen) from compare.py with the stand-in runner.

    The records are empty if compare.py stopped without writing a report."""
    seen = []

    def launch(fw, runner, tasks, extra, threads=None):
        out = {}
        for t in tasks:
            doc = load(t["golden"])
            seen.append([k for k in doc["x-reference"]])
            if doc["type"] == "models.deep_gp":      # no GPy adapter path; compare.py expects a refusal
                out[t["name"]] = {"refused": "stand-in has no deep GP"}
                continue
            r = doc["x-reference"][against]
            op = (t.get("operations") or ["value"])[0]
            if op == "gradient":
                g = {k: (list(v) if isinstance(v, list) else v) for k, v in r["gradient"].items()}
                if corrupt == "gradient":
                    g["likelihood.variance"] *= 1.01
                if corrupt == "NaN gradient":
                    g["likelihood.variance"] = float("nan")
                if corrupt == "gradient key":
                    del g["likelihood.variance"]
                res = {"refused": "stand-in refusal"} if refuse_gradient else {"gradient": g}
            elif op == "bound":
                res = {"bound": {"bound_without_kl": r["bound_without_kl"] + (corrupt == "bound"), "kl": r["kl"]}}
            elif op == "psi":
                res = {"psi": {k: r[k] for k in ("psi0", "psi1", "psi2")}}
                if corrupt == "psi":
                    res["psi"]["psi0"] = [v + 1e-3 for v in r["psi0"]]
            else:
                res = {k: r[k] for k in ("log_likelihood", "mean", "var", "latent_mean", "latent_var") if k in r}
                if corrupt == "log_likelihood":
                    res["log_likelihood"] += 1.0
            out[t["name"]] = res
        return out

    real, argv = compare.launch, sys.argv
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "r.json"
        compare.launch, sys.argv = launch, ["compare.py", framework, "--against", against, "--json", str(path)]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                compare.main()
            code = 0
        except SystemExit as e:
            code = e.code
        finally:
            compare.launch, sys.argv = real, argv
        run.printed = printed.getvalue()
        results = {r["golden"]: r for r in json.loads(path.read_text())["results"]} if path.exists() else {}
    return code, results, seen


def mismatched(results):
    return {n for n, r in results.items() if r["status"] == "mismatch"}


code, res, seen = run()
stored = {p.stem for d in ("examples", "examples/latent") for p in (root / d).glob("*.yaml")
          if "gradient" in ((load(p).get("x-reference") or {}).get(PROFILE) or {})}
checked = {n for n, r in res.items() if "gradient" in r.get("deviation", {})}
check(code == 0 and not mismatched(res), "stored numbers match themselves")
check(stored and checked == stored, "every stored gradient is checked (%d)" % len(stored))
check(set(res["bgplvm_rbf_ard"]["deviation"]) >= {"bound_without_kl", "kl", "psi0", "psi1", "psi2", "gradient"},
      "the GPLVM golden is checked on bound, psi and gradient")
check(all(k == [PROFILE] for k in seen), "the runner sees only the selected profile's record")
for what, want in (("gradient", stored), ("NaN gradient", stored), ("gradient key", stored), ("bound", {"bgplvm_rbf_ard"}),
                   ("psi", {"bgplvm_rbf_ard"})):
    code, res, _ = run(corrupt=what)
    check(code == 1 and mismatched(res) == want, "a wrong %s fails exactly the goldens that store it" % what)
code, res, _ = run(corrupt="log_likelihood")
check(code == 1 and len(mismatched(res)) == 10, "a wrong log likelihood fails all 10 prediction goldens")
code, res, _ = run(refuse_gradient=True)
check(code == 1 and res["ftc_rbf_white"]["status"] == "refused", "the reference framework may not refuse a stored gradient")
code, res, _ = run(refuse_gradient=True, framework="gpflow")
check(res["ftc_rbf_white"]["status"] == "match" and "refused" in res["ftc_rbf_white"]["gradient"],
      "another framework's gradient refusal is recorded, not failed")
code, res, _ = run(framework="gpflow")
check(res["bgplvm_rbf_ard"]["status"] == "skipped", "GPLVM golden skipped for a framework without bound and psi")
code, res, _ = run()
other = {n for n, r in res.items() if r.get("other_profile")}
check(code == 0 and len(other) == 10 and all(res[n]["status"] == "skipped" for n in other),
      "goldens without the --against profile are skipped, not failed")
check(res["ftc_linear_fixed"]["reason"] == "not compared: reference is independent@linear_basis, not " + PROFILE
      and "reference is gpflow@2.11.2" in res["vi_bernoulli"]["reason"],
      "a skipped golden names the profile that holds its reference")
check("11 compared (0 mismatched), 1 refused, 0 errors, 10 not compared" in run.printed
      and "omit --against" in run.printed, "the summary counts goldens not compared")
# A mistyped profile must not look like a pass: every golden would be skipped, with exit code 0.
code, res, seen = run(against="gpy@1.61.0")
check(code not in (0, None) and not res and not seen, "an undeclared --against profile fails before any framework runs")
check("gpy@1.61.0" in str(code) and PROFILE in str(code), "the error names the undeclared profile and lists the declared ones")
# A declared profile that some goldens lack still skips them.
code, res, _ = run(against="gpy@1.13.2")
check(code == 0 and res["bgplvm_rbf_ard"]["status"] == "skipped" and res["ftc_rbf_white"]["status"] == "match",
      "a declared profile still skips the goldens that lack it")
# A retired profile is still declared, and goldens may still hold its records.
declared = compare.load_profiles
def retired(*args):
    profiles, default = declared(*args)
    return {**profiles, "gpy@1.13.2": {**profiles["gpy@1.13.2"], "status": "retired"}}, default
compare.load_profiles = retired
code, res, _ = run(against="gpy@1.13.2")
compare.load_profiles = declared
check(code == 0 and res["ftc_rbf_white"]["status"] == "match", "a retired profile is accepted")
# A run that compares nothing must not look like a pass either, whether the goldens are skipped or refused.
code, res, seen = run(against="independent@quadrature")
check(code == 1 and not seen and res and all(r["status"] == "skipped" for r in res.values()),
      "a declared profile that no compared golden holds fails, and the report is written")
check("nothing was compared" in run.printed, "the output says that nothing was compared")
code, res, _ = run(framework="gpy", against="independent@deep_frozen_eps")
check(code == 1 and res["deep_two_layer"]["status"] == "refused" and res["deep_two_layer"]["ok"],
      "a run whose only golden is refused, as expected, compares nothing and fails")
sys.exit(1 if bad else 0)
