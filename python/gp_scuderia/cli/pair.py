"""Compare the speed of one framework in two environments, base and subject (CIP-0011).

    gp-scuderia pair gpy --base base/bin/python --subject subject/bin/python --data data --json pair.json

Both environments need the same gp-scuderia and the framework under test; `--data` is written by
`gp-scuderia benchmarks generate`. Every case is timed in both environments one after the other, in a new
process each time, and the order swaps from round to round. Slow drift of the machine then falls on both
sides alike. Each round gives one ratio, subject over base, of the median seconds. The report has the median
ratio over the rounds and an interval for it.

By default the exit code does not depend on speed. `--fail-over R` makes this a gate:

    slower         the median ratio is above R and the whole interval is above 1       exit 1
    inconclusive   the median ratio is above R but the interval reaches 1 or below     exit 3
    failed         a runner failed, or the two environments computed different numbers exit 1, gate or not

`--fail-over PATTERN=R` sets the limit of the cases that match, for example a difference already accepted:
`--fail-over 1.25 --fail-over 'timing_coregionalized__*=3'`. The last one that matches a case applies.

An inconclusive case needs more rounds or a quieter machine; it is not a pass. Run `pair` with the same
environment on both sides first: its ratios should be near 1, and their spread is the smallest difference
this machine can show.
"""
import argparse, fnmatch, json, math, os, pathlib, subprocess, sys, time

import numpy as np

from ..paths import checkout, root as _data_root
from . import benchmarks as B
from .harness import launch

root = _data_root()
MIN_GATE_ROUNDS = 5          # the fewest rounds whose range covers the median with probability over 0.9
LEVEL = 0.9
SIDES = ("base", "subject")

PROBE = """
import hashlib, importlib.metadata as md, json, pathlib, platform, sys
import gp_scuderia
here = pathlib.Path(gp_scuderia.__file__).parent
h = hashlib.sha256()
for f in sorted(here.rglob("*.py")):
    h.update(str(f.relative_to(here)).encode() + f.read_bytes())
v = {}
for p in sys.argv[1:]:
    try:
        v[p] = md.version(p)
    except md.PackageNotFoundError:
        v[p] = None
print(json.dumps({"python": platform.python_version(), "versions": v, "gp_scuderia_source": h.hexdigest()[:16]}))
"""


def median_interval(values, level=LEVEL):
    """(low, high, coverage): the narrowest pair of order statistics that covers the median with probability
    `level`, whatever the distribution. Too few values for that give their range, and its actual coverage."""
    v = sorted(values); n = len(v)
    cover = lambda k: 1 - 2 * sum(math.comb(n, i) for i in range(k)) / 2.0 ** n
    k = max([k for k in range(1, n // 2 + 1) if cover(k) >= level], default=1)
    return v[k - 1], v[n - k], max(cover(k), 0.0)


def parse_limit(text):
    """(pattern, ratio) from 'RATIO' or 'PATTERN=RATIO'."""
    pattern, _, ratio = text.rpartition("=")
    ratio = float(ratio)                     # a ValueError is reported by argparse
    if not 1 <= ratio < math.inf:
        raise argparse.ArgumentTypeError("a limit is a ratio of at least 1, not %s" % ratio)
    return pattern or "*", ratio


def limit_for(name, limits):
    return next((r for p, r in reversed(limits) if fnmatch.fnmatch(name, p)), None)


def verdict(median, low, limit):
    if limit is None:
        return "reported"
    if median <= limit:
        return "ok"
    return "slower" if low > 1 else "inconclusive"


def disagreement(op, a, b, tol):
    """Why two results of one operation are not the same calculation, or None. A subject that is fast because
    it computes something else is not faster. Tolerances are the benchmark's own."""
    if op == "gradient":
        dev, why = B.gradient_deviation(b["gradient"], a["gradient"], tol["gradient"])
        return None if dev <= 1 else "gradient: %s" % (why or "%.3g times the tolerance" % dev)
    pairs = [(k, a["bound"][k], b["bound"][k]) for k in ("bound_without_kl", "kl")] if op == "bound" else \
            [(k, a[k], b[k]) for k in ("log_likelihood", "mean", "var")]
    for k, x, y in pairs:
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.shape != y.shape:
            return "%s: shapes %s and %s" % (k, x.shape, y.shape)
        dev = float(np.max(np.abs(x - y)))
        if not dev <= tol[k]:               # also catches NaN
            return "%s differs by %.3g, tolerance %.3g" % (k, dev, tol[k])
    return None


def probe(python, packages):
    env = dict(os.environ, GPSCUDERIA_ROOT=str(root))
    if checkout():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(checkout() / "python"), os.environ.get("PYTHONPATH")]))
    try:
        p = subprocess.run([python, "-c", PROBE, *packages], env=env, capture_output=True, text=True)
    except OSError as e:
        raise SystemExit("pair: cannot run %s: %s" % (python, e))
    if p.returncode:
        raise SystemExit("pair: %s cannot import gp_scuderia:\n%s" % (python, p.stderr.strip()[-500:]))
    return json.loads(p.stdout)


def summarise(op, runs, tol, limit):
    """One operation of one case. `runs` holds, per round, {side: raw result}."""
    for side in SIDES:
        for i, r in enumerate(runs):
            if "error" in r[side]:
                return {"operation": op, "verdict": "failed", "reason": "%s, round %d: %s" % (side, i + 1, r[side]["error"][:300])}
    refused = {side: [r[side]["refused"] for r in runs if "refused" in r[side]] for side in SIDES}
    if all(len(refused[s]) == len(runs) for s in SIDES):
        return {"operation": op, "verdict": "skipped", "reason": refused["subject"][0][:200]}
    if any(refused.values()):
        side = next(s for s in SIDES if refused[s])
        return {"operation": op, "verdict": "failed", "reason": "only %s refuses: %s" % (side, refused[side][0][:200])}
    if any("timing" not in r[s] for r in runs for s in SIDES):
        return {"operation": op, "verdict": "skipped", "reason": "the runner does not time this operation"}
    seconds = {s: [r[s]["timing"]["seconds_median"] for r in runs] for s in SIDES}
    ratios = [y / x for x, y in zip(seconds["base"], seconds["subject"])]
    low, high, coverage = median_interval(ratios)
    med = float(np.median(ratios))
    out = {"operation": op, "verdict": verdict(med, low, limit), "ratio": med, "ratio_low": low, "ratio_high": high,
           "coverage": coverage, "limit": limit, "ratios": ratios, "seconds": seconds,
           "seconds_cold": {s: [r[s]["timing"]["seconds_cold"] for r in runs] for s in SIDES}}
    why = next(filter(None, (disagreement(op, r["base"], r["subject"], tol) for r in runs)), None)
    if why:
        out.update(verdict="failed", reason="the environments disagree: " + why)
    return out


def exit_code(results):
    seen = [r["verdict"] for r in results]
    if {"slower", "failed"} & set(seen) or not any(v != "skipped" for v in seen):
        return 1
    return 3 if "inconclusive" in seen else 0


def pair(fw, base, subject, data, tier="pr", rounds=MIN_GATE_ROUNDS, threads="all", repeats=None, pattern=None,
         limits=(), run=launch):
    """The report as a dict. `limits` is a list of (case pattern, ratio). `run` is the launcher, replaced in tests."""
    cases = B.TimingCases(fw, data, tier); rn = cases.runner
    if rn["kind"] != "python":
        raise SystemExit("pair: %s has a %s runner; pair covers Python frameworks only" % (fw, rn["kind"]))
    # absolute(), not resolve(): the python of a virtual environment is a symlink, and following it leaves the environment
    python = {"base": str(pathlib.Path(base).absolute()), "subject": str(pathlib.Path(subject).absolute())}
    env = {s: dict(probe(python[s], rn.get("versions", [])), interpreter=python[s]) for s in SIDES}
    if env["base"]["gp_scuderia_source"] != env["subject"]["gp_scuderia_source"]:
        raise SystemExit("pair: the two environments have different versions of gp-scuderia, so the timing code differs")
    names = [n for n in cases.docs if not pattern or fnmatch.fnmatch(n, pattern)]
    for p, _ in limits:
        if not any(fnmatch.fnmatch(n, p) for n in names):
            raise SystemExit("pair: --fail-over %s matches no case" % p)
    tasks = {n: cases.tasks(n, repeats) for n in names if not cases.why_not(n)}
    runs = {(n, op): [] for n, ops in tasks.items() for op in ops}
    load, t0 = os.getloadavg()[0] if hasattr(os, "getloadavg") else None, time.time()
    if load is not None and load > 0.5 * (os.cpu_count() or 1):
        print("pair: warning: the load average is %.1f on %d CPUs before starting; timings will be noisy"
              % (load, os.cpu_count()), file=sys.stderr)
    for i in range(rounds):
        for n, ops in tasks.items():
            got = {}
            for side in SIDES if i % 2 == 0 else SIDES[::-1]:
                runtime = {}
                got[side] = run(fw, rn, list(ops.values()), {}, threads=1 if threads == "1" else None,
                                python=python[side], runtime=runtime)
                env[side].setdefault("blas", runtime.get("blas"))
            for op, t in ops.items():
                runs[n, op].append({side: got[side][t["name"]] for side in SIDES})
        print("pair: round %d of %d done, %.0f s" % (i + 1, rounds, time.time() - t0), file=sys.stderr)
    if env["base"].get("blas") != env["subject"].get("blas"):
        print("pair: warning: the environments use different BLAS libraries: %s and %s"
              % (env["base"].get("blas"), env["subject"].get("blas")), file=sys.stderr)
    results = []
    for n in names:
        if n not in tasks:
            results.append(dict(cases.record(n), operation=None, verdict="skipped", reason=str(cases.why_not(n))))
            continue
        tol = cases.specs[n.split("__")[0]]["tolerance"]
        results += [dict(cases.record(n), **summarise(op, runs[n, op], tol, limit_for(n, limits))) for op in tasks[n]]
    return {"paired_timing": True, "benchmark_framework": fw, "tier": tier, "threads": threads, "rounds": rounds,
            "repeats": repeats, "fail_over": [list(x) for x in limits], "self_pair": python["base"] == python["subject"],
            "environments": env, "hardware": B.hardware(), "load_average_before": load,
            "seconds": round(time.time() - t0, 1), "results": results}


def show(doc):
    print("%-34s %-9s %10s %10s %7s  %-15s %s" % ("case", "operation", "base", "subject", "ratio", "interval", "verdict"))
    for r in doc["results"]:
        if "ratio" in r:
            print("%-34s %-9s %9.4gs %9.4gs %7.3f  %.3f to %.3f  %s" % (
                r["name"], r["operation"], np.median(r["seconds"]["base"]), np.median(r["seconds"]["subject"]), r["ratio"],
                r["ratio_low"], r["ratio_high"], r["verdict"] + (": " + r["reason"][:80] if r.get("reason") else "")))
        else:
            print("%-34s %-9s %s: %s" % (r["name"], r["operation"] or "-", r["verdict"], r["reason"][:80]))
    timed = [r for r in doc["results"] if "ratio" in r]
    if timed:
        worst = max(timed, key=lambda r: abs(math.log(r["ratio"])))
        print("%d timed. Furthest median ratio from 1: %.3f (%s, %s)." % (len(timed), worst["ratio"], worst["name"], worst["operation"]))
        print("The intervals cover the median ratio with probability %.2f." % timed[0]["coverage"])
        if doc["self_pair"]:
            print("Base and subject are the same environment: every difference from 1 is noise.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("framework")
    ap.add_argument("--base", required=True, metavar="PYTHON", help="interpreter of the base environment")
    ap.add_argument("--subject", required=True, metavar="PYTHON", help="interpreter of the environment under test")
    ap.add_argument("--data", required=True)
    ap.add_argument("--tier", default="pr", choices=["pr", "scheduled"])
    ap.add_argument("--rounds", type=int, default=MIN_GATE_ROUNDS)
    ap.add_argument("--repeats", type=int, help="timed calls per process (default: the benchmark's own)")
    ap.add_argument("--threads", default="all", choices=["1", "all"])
    ap.add_argument("--case", metavar="PATTERN", help="only cases that match, for example 'timing_exact__*'")
    ap.add_argument("--fail-over", type=parse_limit, action="append", default=[], metavar="[PATTERN=]RATIO",
                    help="fail when a median ratio is above this; repeat it with a case pattern for exceptions")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.rounds < 1 or (a.repeats is not None and a.repeats < 1):
        ap.error("--rounds and --repeats must be at least 1")
    if a.fail_over and a.rounds < MIN_GATE_ROUNDS:
        ap.error("--fail-over needs at least %d rounds" % MIN_GATE_ROUNDS)
    doc = pair(a.framework, a.base, a.subject, a.data, a.tier, a.rounds, a.threads, a.repeats, a.case, a.fail_over)
    show(doc)
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.json).write_text(json.dumps(doc, indent=2) + "\n")
    return exit_code(doc["results"])


if __name__ == "__main__":
    sys.exit(main())
