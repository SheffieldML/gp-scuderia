"""Shared runner plumbing for compare.py and benchmarks.py (CIP-0003)."""
import importlib.metadata as md, json, pathlib, sys

from ..paths import checkout, root as _data_root

root = _data_root()


def versions(runner):
    out = {}
    for p in runner.get("versions", []):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


THREAD_VARS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "VECLIB_MAXIMUM_THREADS": "1", "JULIA_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
               "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1",
               "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}


def excerpt(text, head=1500, tail=300):
    """The start and end of a crashed runner's stderr: the cause is often on the first lines."""
    text = text.strip()
    if len(text) <= head + tail:
        return text
    return "%s\n... [%d characters omitted] ...\n%s" % (text[:head], len(text) - head - tail, text[-tail:])


def launch(fw, runner, tasks, extra, threads=None, python=None, runtime=None):
    """Run tasks through the process-level contract (task file in, result file out).

    A crash of the whole process triggers one isolated retry per task, so one bad golden
    cannot hide the others; a task that still crashes is reported as an error.
    `python` is the interpreter for a Python runner (default: this one). `runtime`, a dict, receives what the
    runner reports about its own process.
    """
    import os, subprocess, tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    env = dict(os.environ, GPSCUDERIA_ROOT=str(root))
    if checkout():          # an installed package is importable already
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(checkout() / "python"), os.environ.get("PYTHONPATH")]))
    elif runner["kind"] != "python":
        raise SystemExit("%s: the %s runner needs a gp-scuderia checkout; the installed package covers "
                         "Python frameworks only" % (fw, runner["kind"]))
    if threads == 1:        # best effort: the variables the numerical libraries in use are known to honour
        env.update(THREAD_VARS)
    if runner["kind"] == "octave" and not os.environ.get(runner["env"]):
        raise SystemExit("Set %s to a %s checkout." % (runner["env"], fw))

    def once(batch, tag):
        task, out = tmp / (tag + "-task.json"), tmp / (tag + "-result.json")
        # the lowest contract version that covers the batch, so older runners keep working
        ops = [o for t in batch for o in t.get("operations", [])]
        ver = 3 if {"bound", "psi"} & set(ops) else 2 if any("operations" in t for t in batch) else 1
        task.write_text(json.dumps({"schema": "gp-scuderia-task/%d" % ver, "tasks": batch}))
        if runner["kind"] in ("octave", "r", "julia"):
            tool = {"octave": ["octave-cli", "--no-gui"], "r": ["Rscript", "--vanilla"],
                    "julia": [os.environ.get("JULIA", "julia"), "--project=" + str(root / "julia")]}[runner["kind"]]
            cmd = tool + [str(root / runner["script"])]
            env.update(GPSCUDERIA_TASK=str(task), GPSCUDERIA_OUT=str(out))
        else:
            cmd = [python or sys.executable, "-m", "gp_scuderia.run", "--entry", runner["entry"],
                   "--task", str(task), "--out", str(out)]
        p = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if p.returncode != 0 or not out.exists():
            return None, "runner crashed (rc=%s): %s" % (p.returncode, excerpt(p.stderr))
        got = json.loads(out.read_text())
        if runtime is not None:
            runtime.update(got.get("runtime") or {})
        return got, None

    raw, why = once(tasks, "batch")
    if raw is None:
        results = {}
        for t in tasks:
            r, why = once([t], t["name"])
            results[t["name"]] = r["results"][t["name"]] if r else {"error": why}
        return results
    for k in ("octave", "r", "julia", fw):
        if k in raw:
            extra[k] = raw[k]
    return raw["results"]
