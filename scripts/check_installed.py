"""Check an installed gp-scuderia from outside the checkout (CIP-0011).

Usage: python scripts/check_installed.py <python of an environment with the wheel and GPy 1.16.0>
"""
import hashlib, os, pathlib, subprocess, sys, tempfile

checkout = pathlib.Path(__file__).resolve().parents[1]
python = os.path.abspath(sys.argv[1])          # not resolve(): a venv's python is a symlink
command = str(pathlib.Path(python).parent / "gp-scuderia")
DIRS = ("schemas", "registry", "examples", "references", "benchmarks", "frameworks", "ci")
work = tempfile.TemporaryDirectory()
clean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "GPSCUDERIA_ROOT")}
bad = 0


def check(ok, label, detail=""):
    global bad
    print(("ok   " if ok else "FAIL ") + label + ("" if ok else ": " + detail[-600:]))
    bad += not ok


def run(*cmd, **env):
    p = subprocess.run(cmd, cwd=work.name, env={**clean, **env}, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def digest(base):
    return {str(f.relative_to(base)): hashlib.sha256(f.read_bytes()).hexdigest()
            for d in DIRS for f in sorted((base / d).rglob("*")) if f.is_file()}


code, out, err = run(python, "-c", "from gp_scuderia import paths; print(paths.root()); print(paths.checkout())")
check(code == 0, "package imports and finds its data", err)
if code:
    sys.exit(1)
data, where = out.split("\n")[:2]
data = pathlib.Path(data)
check(where == "None" and data.name == "_data" and checkout not in data.parents, "data is the installed copy", out)
tracked = subprocess.run(["git", "-C", str(checkout), "ls-files", "-z", "--", *DIRS], capture_output=True, text=True).stdout
before, source = digest(data), digest(checkout)
check(before == {k: source[k] for k in tracked.split("\0") if k}, "installed data is exactly the tracked data",
      str(sorted(set(before) ^ set(source))))

code, out, err = run(command, "validate")
check(code == 0 and out.count("\nok ") > 20, "validate passes", out + err)
code, out, err = run(command, "pins", "gpy@1.16.0")
check(code == 0 and out == (checkout / "ci/pinned-gpy-1.16.0.txt").read_text(), "pins prints the profile's install file", err)
check(run(command, "pins", "independent@linear_basis")[0] != 0, "pins refuses a profile with no install file")
code, out, err = run(command, "compare", "gpy", "--against", "gpy@1.16.0")
check(code == 0 and out.count(" match ") == 11, "compare gpy matches all 11 goldens", out + err)
code, out, err = run(command, "compare", "gpmat", GPMAT=work.name)
check(code != 0 and "needs a gp-scuderia checkout" in err, "a runner that needs a checkout says so", out + err)
code, out, err = run(python, str(checkout / "scripts/make_references.py"), "--profile", "gpy@1.16.0", GPSCUDERIA_ROOT=str(data))
check(code != 0 and "refusing to write" in err, "make_references refuses installed data", out + err)
check(digest(data) == before, "installed data is unchanged")
sys.exit(1 if bad else 0)
