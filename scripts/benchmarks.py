"""Checkout shim for gp_scuderia.cli.benchmarks, where the code lives (CIP-0011)."""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
from gp_scuderia.cli import benchmarks as _module

if __name__ == "__main__":
    sys.exit(_module.main())
sys.modules[__name__] = _module      # importers get the real module, private names included
