"""Where the data directories live: schemas, registry, examples, references, benchmarks, frameworks, ci.

root() is GPSCUDERIA_ROOT if set, otherwise the checkout this package sits in, otherwise the data
installed with the package (CIP-0011). Standard library only.
"""
import os
import pathlib

_PACKAGE = pathlib.Path(__file__).resolve().parent
_DATA = _PACKAGE / "_data"


def _is_root(path):
    return (path / "schemas").is_dir() and (path / "references").is_dir()


def checkout():
    """The checkout this package is running from, or None when it is installed."""
    top = _PACKAGE.parents[1]
    return top if _PACKAGE.parent.name == "python" and _is_root(top) else None


def root():
    env = os.environ.get("GPSCUDERIA_ROOT")
    if env:
        path = pathlib.Path(env).resolve()
        if not _is_root(path):
            raise FileNotFoundError("GPSCUDERIA_ROOT=%s has no schemas/ and references/" % env)
        return path
    path = checkout() or _DATA
    if not _is_root(path):
        raise FileNotFoundError("no gp-scuderia data in %s" % path)
    return path


def refuse_installed(path):
    """Stop anything that writes goldens from touching installed data. The system under test must
    never regenerate its own references (CIP-000E)."""
    if pathlib.Path(path).resolve().name == _DATA.name:
        raise SystemExit("refusing to write: %s is installed, read-only gp-scuderia data" % path)
