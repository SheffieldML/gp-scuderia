"""Check the benchmark tier and admission rules (CIP-0008, step 3) without any framework.

- admission: a deep benchmark must state its Monte Carlo handling and the models it requires; a benchmark's
  tier is absent or deep; a standard_error comparison needs a positive se_factor
- tier membership: deep cases belong to the deep tier only, and the main suite's cases keep their tiers
- golden selection: a deep golden is run by `--tier deep` only, and a main golden never by it
- framework files: `models` must name registry model types; a golden needing an undeclared model is skipped
"""
import copy, pathlib, sys, tempfile, shutil
import yaml

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts")); sys.path.insert(0, str(root / "python"))
import benchmarks as B
import frameworks as F

fails = []


def check(ok, msg):
    print("%-5s %s" % ("ok" if ok else "FAIL", msg))
    if not ok:
        fails.append(msg)


def refused(b):
    try:
        B.admit(copy.deepcopy(b))
    except ValueError:
        return True
    return False


deep = {"name": "deep_probe", "tier": "deep", "monte_carlo": {"handling": "analytic"},
        "requires": {"models": ["deep_gp"]}}
check(not refused(deep), "a deep benchmark stating analytic Monte Carlo handling and requires.models is admitted")
check(not refused({"name": "frozen", "tier": "deep", "monte_carlo": {"handling": "frozen_noise"},
                   "requires": {"models": ["deep_gp"]}}), "frozen_noise handling is admitted")
check(not refused({"name": "se", "tier": "deep", "monte_carlo": {"handling": "standard_error", "se_factor": 4},
                   "requires": {"models": ["deep_gp"]}}), "standard_error with se_factor 4 is admitted")
no_mc = {k: v for k, v in deep.items() if k != "monte_carlo"}
check(refused(no_mc), "a deep benchmark with no monte_carlo block is refused")
check(refused({**deep, "monte_carlo": {"handling": "maybe"}}), "an unknown handling is refused")
check(refused({**deep, "monte_carlo": {"handling": "standard_error"}}), "standard_error without se_factor is refused")
check(refused({**deep, "monte_carlo": {"handling": "standard_error", "se_factor": 0}}), "se_factor 0 is refused")
check(refused({k: v for k, v in deep.items() if k != "requires"}), "a deep benchmark with no requires is refused")
check(refused({**deep, "requires": {"models": []}}), "a deep benchmark with an empty requires.models is refused")
check(refused({**deep, "tier": "pr"}), "a benchmark tier of pr is refused (pr and scheduled are per-case)")
check(not refused({"name": "main", "grid": {"n": [10]}}), "a main-suite benchmark without a tier is admitted")

grid = {"name": "deep_grid", "tier": "deep", "monte_carlo": {"handling": "analytic"},
        "requires": {"models": ["deep_gp"]}, "grid": {"n": [10, 20], "input_dim": [1]}}
cases = B.expand_grid(grid)["cases"]
check(all(c["tiers"] == ["deep"] for c in cases) and len(cases) == 2,
      "deep cases belong to the deep tier only: %s" % [c["tiers"] for c in cases])
main = B.expand_grid({"name": "main", "grid": {"n": [10, 20]}, "tiers": {"pr": {"n": [10]}}})["cases"]
check([c["tiers"] for c in main] == [["scheduled", "pr"], ["scheduled"]], "the main suite keeps scheduled and pr membership")

check(B.bench_in_tier(deep, "deep") and not B.bench_in_tier(deep, "pr") and not B.bench_in_tier(deep, "scheduled"),
      "a deep benchmark is generated for the deep tier only")
check(B.bench_in_tier({"name": "m"}, "pr") and B.bench_in_tier({"name": "m"}, "scheduled")
      and not B.bench_in_tier({"name": "m"}, "deep"), "a main benchmark is generated for pr and scheduled, not deep")
check(B.bench_in_tier(deep, None) and B.bench_in_tier({"name": "m"}, None), "no tier filter generates everything")

check(B.golden_in_tier({"x-benchmark-tier": "deep"}, "deep") and not B.golden_in_tier({"x-benchmark-tier": "deep"}, "pr"),
      "a deep golden is run by the deep tier only")
check(B.golden_in_tier({}, "pr") and not B.golden_in_tier({}, "deep"), "a main golden is never run by the deep tier")

gpc = F.load_frameworks()["gpc"]
doc = {"x-requires": {"models": ["deep_gp"]}}
undeclared = {k: v for k, v in gpc.items() if k != "models"}
check(B.model_gaps(undeclared, doc) == ["deep_gp"], "a framework that does not declare deep_gp has a gap for a deep golden")
check(B.model_gaps(gpc, doc) == [], "gpc declares deep_gp, so it has no gap for a deep golden")
check(B.model_gaps({"models": ["deep_gp"]}, doc) == [], "a framework declaring deep_gp has no gap")
check(B.model_gaps(gpc, {}) == [], "a golden with no requires has no model gap")

tmp = pathlib.Path(tempfile.mkdtemp())
try:
    for name in ("gpc",):
        shutil.copy(root / "frameworks" / (name + ".yaml"), tmp / (name + ".yaml"))
    text = (tmp / "gpc.yaml").read_text()
    (tmp / "gpc.yaml").write_text(text + "models: [deep_gpx]\n")
    try:
        F.load_frameworks(directory=tmp)
        check(False, "an unknown models entry is refused when the framework file loads")
    except ValueError:
        check(True, "an unknown models entry is refused when the framework file loads")
    (tmp / "gpc.yaml").write_text(text + "models: [deep_gp]\n")
    loaded = F.load_frameworks(directory=tmp)
    check(loaded["gpc"]["models"] == ["deep_gp"], "a registry model type loads")
finally:
    shutil.rmtree(tmp)

sys.exit(1 if fails else 0)
