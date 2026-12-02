#!/usr/bin/env python3
"""Ensure loader modules import only the standard library, numpy and their framework.

Usage:
  python scripts/check_loader_isolation.py
  python scripts/check_loader_isolation.py --vendored <path>   # warn on drift from gp-scuderia source

Exit status is non-zero if a loader imports from gp_scuderia or an undeclared third-party package.
"""
import argparse
import ast
import hashlib
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[1]
loaders_dir = root / "python" / "gp_scuderia" / "loaders"

# Per-loader third-party packages that are allowed in addition to the stdlib and numpy.
ALLOWED = {
    "gpy_loader.py": {"numpy", "GPy"},
}

STDLIB_HINTS = {
    "ast", "builtins", "collections", "contextlib", "copy", "dataclasses", "enum",
    "functools", "hashlib", "importlib", "inspect", "io", "itertools", "json",
    "math", "numbers", "operator", "os", "pathlib", "re", "sys", "typing",
    "warnings",
}


def top_level(name):
    return name.split(".")[0]


def imports_of(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.add(top_level(alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.module is None:
                # relative import of the package itself (from . import Refused)
                out.add("gp_scuderia")
                continue
            if node.level:
                # relative: from . import X or from ..x import y — still gp_scuderia
                out.add("gp_scuderia")
                if node.module:
                    out.add(top_level(node.module))
                continue
            if node.module:
                out.add(top_level(node.module))
    return out


def check_loader(path):
    allowed = ALLOWED.get(path.name, set()) | STDLIB_HINTS | {"numpy"}
    # Loaders may import sibling contract symbols via relative import of the package.
    # Treat `from . import Refused` as OK by allowing the loaders package itself when
    # the import resolves only to loaders/__init__.py names. Relative imports set
    # gp_scuderia above; permit that for the package's own __init__ only via a
    # second pass that rewrites: relative imports of `.` are the loaders package.
    tree = ast.parse(path.read_text(), filename=str(path))
    bad = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = top_level(alias.name)
                if name == "gp_scuderia" or (name not in allowed and name not in STDLIB_HINTS):
                    if name not in allowed:
                        bad.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module is None:
                # from . import Refused, WireExportError — contract, allowed
                continue
            if node.level:
                bad.add("relative import of gp_scuderia.%s" % (node.module or ""))
                continue
            name = top_level(node.module or "")
            if name == "gp_scuderia" or name not in allowed:
                if name not in allowed:
                    bad.add(node.module)
    return sorted(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vendored", type=pathlib.Path,
                    help="Optional host copy to compare against gp-scuderia source (warn only)")
    a = ap.parse_args()
    bad = 0
    for path in sorted(loaders_dir.glob("*_loader.py")):
        offenders = check_loader(path)
        if offenders:
            print("FAIL %s imports %s" % (path.relative_to(root), offenders))
            bad += 1
        else:
            print("ok   %s" % path.relative_to(root))
    # __init__.py must not import a framework
    init = loaders_dir / "__init__.py"
    if init.exists():
        tree = ast.parse(init.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = None
                if isinstance(node, ast.Import):
                    mod = node.names[0].name
                elif node.module:
                    mod = node.module
                if mod and top_level(mod) not in STDLIB_HINTS and top_level(mod) != "typing":
                    # allow nothing except stdlib in __init__
                    if top_level(mod) not in STDLIB_HINTS:
                        print("FAIL %s imports %s" % (init.relative_to(root), mod)); bad += 1
    if a.vendored:
        src = loaders_dir / a.vendored.name
        if not src.exists():
            print("WARN vendored check: no source %s" % src)
        else:
            h1 = hashlib.sha256(src.read_bytes()).hexdigest()
            h2 = hashlib.sha256(a.vendored.read_bytes()).hexdigest()
            if h1 != h2:
                print("WARN vendored %s has drifted from %s" % (a.vendored, src))
            else:
                print("ok   vendored %s matches source" % a.vendored)
    print("loader isolation: %s" % ("FAIL" if bad else "ok"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
