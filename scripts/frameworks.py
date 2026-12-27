"""Checkout shim for gp_scuderia.cli.frameworks, where the code lives (CIP-0011)."""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
from gp_scuderia.cli import frameworks as _module

sys.modules[__name__] = _module      # importers get the real module, private names included
