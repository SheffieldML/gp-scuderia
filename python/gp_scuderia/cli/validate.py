#!/usr/bin/env python3
"""Validate examples against the schema and check registry consistency.

Usage: python scripts/validate.py   (needs pyyaml, jsonschema)
Exit status is non-zero on any failure, including when a tests/invalid/*
file unexpectedly validates, a tests/valid/* file is rejected, or a
tests/invalid_crossfield/* file passes the cross-field check.
"""
import json, sys
import yaml
from jsonschema import Draft202012Validator

from ..paths import root as _data_root
from ..references import is_structured_reference, load_profiles

root = _data_root()
schema = json.loads((root / "schemas/model.schema.json").read_text())
validator = Draft202012Validator(schema)
registry = yaml.safe_load((root / "registry/types.yaml").read_text())
portable = {t["portable"] for t in registry["types"]}
reserved_models = set(registry.get("reserved_models", {}))
frameworks = ["gpy", "gpc", "gpmat", "gpytorch", "gpflow", "gpjax"]


def tags(node):
    yield node["type"]
    for p in node.get("parts", []):
        yield from tags(p)


def latent_errors(doc):
    """Cross-field rules for latent models (CIP-0006) that JSON Schema cannot state."""
    if "latent" not in doc:
        return []
    lat, errs = doc["latent"], []
    mean, dim = lat["mean"], lat["dim"]
    if any(len(r) != dim for r in mean):
        errs.append("latent.mean width != latent.dim")
    if len(mean) != len(doc["data"]["Y"]):
        errs.append("latent.mean rows != data.Y rows")
    if "variance" in lat and [len(r) for r in lat["variance"]] != [len(r) for r in mean]:
        errs.append("latent.variance shape != latent.mean shape")
    if any(len(r) != dim for r in doc.get("inducing_inputs", [])):
        errs.append("inducing_inputs width != latent.dim")
    return errs


def vi_errors(doc):
    """Size rules for the variational block (CIP-0001) that JSON Schema cannot state."""
    if "variational" not in doc:
        return []
    v, errs = doc["variational"], []
    n = len(doc["inducing_inputs"]) if doc.get("approximation") == "dtcvar" and "inducing_inputs" in doc \
        else len(doc.get("data", {}).get("Y", []))
    if len(v["q_mean"]) != n:
        errs.append("variational.q_mean length != number of variational points")
    if [len(r) for r in v["q_chol"]] != [n] * n:
        errs.append("variational.q_chol is not n x n")
    elif any(v["q_chol"][i][j] != 0 for i in range(n) for j in range(i + 1, n)):
        errs.append("variational.q_chol is not lower triangular")
    elif any(v["q_chol"][i][i] <= 0 for i in range(n)):
        errs.append("variational.q_chol has a non-positive diagonal")
    if doc.get("output_dim", 1) != 1 or any(len(r) != 1 for r in doc.get("data", {}).get("Y", [])):
        errs.append("variational documents are single output in 0.1")
    return errs


def integrate_errors(doc):
    """Cross-field rules for `integrate` (CIP-0007): every target resolves to a positive parameter
    of a kernel or likelihood node and has a prior.log_gaussian on that node."""
    if "integrate" not in doc:
        return []
    errs = []
    for path in doc["integrate"]["target"]:
        parts = path.split(".")
        node = doc
        # kernel.parts.0.variance: walk dicts by key and 'parts' lists by index
        for i, p in enumerate(parts[:-1]):
            try:
                node = node[int(p)] if isinstance(node, list) else node[p]
            except (KeyError, IndexError, ValueError):
                errs.append("integrate.target %s: no such node" % path); break
        else:
            name = parts[-1]
            if name not in node:
                errs.append("integrate.target %s: no such parameter" % path)
            elif not isinstance(node[name], (int, float)):
                errs.append("integrate.target %s: only scalar parameters can be integrated" % path)
            pr = node.get("priors", {}).get(name)
            if pr is None:
                errs.append("integrate.target %s: no prior on the parameter" % path)
            elif pr["type"] != "prior.log_gaussian" or not {"mu", "sigma"} <= set(pr) or pr["sigma"] <= 0:
                errs.append("integrate.target %s: prior must be prior.log_gaussian with mu and sigma > 0" % path)
    return errs


def load(path):
    text = path.read_text()
    return json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)


def deep_errors(doc):
    """Shape rules for a deep GP (CIP-0008) that JSON Schema cannot state."""
    if doc.get("type") != "models.deep_gp":
        return []
    X, Y, errs = doc["data"]["X"], doc["data"]["Y"], []
    width = len(X[0])
    if "input_dim" in doc and doc["input_dim"] != width:
        errs.append("data.X width != input_dim")
    if len(Y) != len(X):
        errs.append("data.Y rows != data.X rows")
    prev = width
    for i, layer in enumerate(doc["layers"]):
        tag, din, dout = f"layers[{i}]", prev, layer["output_dim"]
        z = layer["inducing"]["z"]
        M = len(z)
        if any(len(r) != din for r in z):
            errs.append(f"{tag}.inducing.z width != layer input width {din}")
        w = layer["mean_map"]["weight"]
        if len(w) != din or any(len(r) != dout for r in w):
            errs.append(f"{tag}.mean_map.weight is not {din} x {dout}")
        v = layer["variational"]
        if len(v["q_mean"]) != M or any(len(r) != dout for r in v["q_mean"]):
            errs.append(f"{tag}.variational.q_mean is not {M} x {dout}")
        if len(v["q_chol"]) != dout:
            errs.append(f"{tag}.variational.q_chol has {len(v['q_chol'])} factors, expected {dout}")
        else:
            for d, L in enumerate(v["q_chol"]):
                if [len(r) for r in L] != [M] * M:
                    errs.append(f"{tag}.variational.q_chol[{d}] is not {M} x {M}")
                elif any(L[a][b] != 0 for a in range(M) for b in range(a + 1, M)):
                    errs.append(f"{tag}.variational.q_chol[{d}] is not lower triangular")
                elif any(L[a][a] <= 0 for a in range(M)):
                    errs.append(f"{tag}.variational.q_chol[{d}] has a non-positive diagonal")
        prev = dout
    if len(Y[0]) != prev:
        errs.append("data.Y width != last layer output_dim")
    if "output_dim" in doc and doc["output_dim"] != prev:
        errs.append("output_dim != last layer output_dim")
    return errs


def reference_errors(doc, rel):
    """CIP-000E: structured x-reference keys must name a declared profile with provenance."""
    ref = doc.get("x-reference")
    if not isinstance(ref, dict):
        return []
    if not is_structured_reference(ref):
        return []
    profiles, _ = load_profiles(root)
    errs = []
    for key, block in ref.items():
        if key in ("Xnew", "frozen_eps") or not isinstance(block, dict):
            continue
        if key not in profiles:
            errs.append("x-reference key %s is not a declared references/ profile" % key)
            continue
        oracle = block.get("oracle")
        if not isinstance(oracle, dict):
            errs.append("x-reference.%s.oracle must be an object with provenance" % key)
        elif "profile" not in oracle and profiles[key]["oracle"].get("kind") == "library":
            errs.append("x-reference.%s.oracle missing profile id" % key)
    q = doc.get("x-query") or {}
    needs_xnew = any(
        isinstance(v, dict) and "mean" in v
        for k, v in ref.items() if k not in ("Xnew", "frozen_eps")
    )
    if needs_xnew and "Xnew" not in q and "Xnew" not in ref:
        errs.append("%s: structured reference with predictions needs x-query.Xnew" % rel)
    return errs


def main():
    failures = 0
    for path in sorted([*(root / "examples").glob("*.*"), *(root / "examples/latent").glob("*.*"),
                        *(root / "examples/inla").glob("*.*"), *(root / "examples/vi").glob("*.*"),
                        *(root / "examples/deep").glob("*.*")]):
        doc = load(path)
        errs = sorted(validator.iter_errors(doc), key=lambda e: list(e.path))
        kernels = [doc["kernel"]] if "kernel" in doc else [l["kernel"] for l in doc.get("layers", [])]
        used = {doc["type"], doc["likelihood"]["type"], *(t for k in kernels for t in tags(k))}
        unknown = used - portable - reserved_models
        for e in errs:
            print(f"FAIL {path.name}: {list(e.path)}: {e.message}"); failures += 1
        for u in sorted(unknown):
            print(f"FAIL {path.name}: type tag not in registry: {u}"); failures += 1
        for msg in (latent_errors(doc) + vi_errors(doc) + integrate_errors(doc) + deep_errors(doc)
                    + reference_errors(doc, str(path.relative_to(root)))) if not errs else []:
            print(f"FAIL {path.name}: {msg}"); failures += 1
        if "data" in doc and "inducing_inputs" in doc and "latent" not in doc:
            d = doc["input_dim"]
            for name, m in (("data.X", doc["data"]["X"]), ("inducing_inputs", doc["inducing_inputs"])):
                if any(len(r) != d for r in m):
                    print(f"FAIL {path.name}: {name} width != input_dim"); failures += 1
        if not errs and not unknown:
            print(f"ok   {path.name}")

    for path in sorted((root / "tests/invalid").glob("*.yaml")):
        if not list(validator.iter_errors(load(path))):
            print(f"FAIL {path.name}: invalid fixture validated"); failures += 1
        else:
            print(f"ok   invalid/{path.name} rejected")

    for path in sorted((root / "tests/valid").glob("*.yaml")):
        doc = load(path)
        errs = [e.message for e in validator.iter_errors(doc)] or latent_errors(doc) or vi_errors(doc) or integrate_errors(doc) or deep_errors(doc)
        if errs:
            print(f"FAIL valid/{path.name}: {errs[0]}"); failures += 1
        else:
            print(f"ok   valid/{path.name} accepted")

    for path in sorted((root / "tests/invalid_crossfield").glob("*.yaml")):
        doc = load(path)
        if list(validator.iter_errors(doc)):
            print(f"FAIL {path.name}: cross-field fixture must be schema-valid"); failures += 1
        elif not (latent_errors(doc) or vi_errors(doc) or integrate_errors(doc) or deep_errors(doc)):
            print(f"FAIL {path.name}: cross-field violation not detected"); failures += 1
        else:
            print(f"ok   invalid_crossfield/{path.name} rejected")

    for t in registry["types"]:
        for f in frameworks:
            if f not in t:
                print(f"FAIL registry {t['portable']}: missing framework key {f}"); failures += 1
    if not (root / "tests").is_dir():
        print("note tests/ is not installed with the package, so the fixtures were not checked")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
