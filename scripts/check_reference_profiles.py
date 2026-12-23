#!/usr/bin/env python3
"""Validate references/*.yaml against the profile schema and CIP-000E governance rules.

Checks:
  - every references/*.yaml validates against schemas/reference_profile.schema.json
  - retirement rule: at most one active and one previous moving release per framework
    (lts and retired excluded from the moving pair; independent@* unrestricted)
  - references/default.yaml select rules resolve to existing non-retired profiles
  - every examples/**/*.yaml golden resolves via default.yaml to a non-retired profile
"""
import json
import pathlib
import sys

import yaml
from jsonschema import Draft202012Validator

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
from gp_scuderia.references import glob_match

schema = json.loads((root / "schemas/reference_profile.schema.json").read_text())
validator = Draft202012Validator(schema)
refs_dir = root / "references"
bad = 0


def load_profiles():
    global bad
    profiles = {}
    default = None
    for path in sorted(refs_dir.glob("*.yaml")):
        doc = yaml.safe_load(path.read_text()) or {}
        errs = sorted(validator.iter_errors(doc), key=lambda e: list(e.path))
        if errs:
            for e in errs:
                print("FAIL %s: %s" % (path.relative_to(root), e.message))
                bad += 1
            continue
        if doc.get("id") == "default":
            default = doc
            continue
        pid = doc["id"]
        prev = profiles.get(pid)
        if prev is not None:
            if prev.get("status") != "retired" and doc.get("status") == "retired":
                continue
            if prev.get("status") == "retired" and doc.get("status") != "retired":
                profiles[pid] = doc
                continue
            print("FAIL duplicate profile id %s in %s" % (pid, path.name)); bad += 1
            continue
        profiles[pid] = doc
    return profiles, default


def retirement_ok(profiles):
    global bad
    by_fw = {}
    for pid, doc in profiles.items():
        if doc["oracle"].get("kind") != "library":
            continue
        if doc["status"] in ("retired", "lts"):
            continue
        fw = doc["oracle"]["framework"]
        by_fw.setdefault(fw, []).append((pid, doc["status"]))
    for fw, items in by_fw.items():
        statuses = [s for _, s in items]
        n_active = statuses.count("active")
        n_previous = statuses.count("previous")
        if n_active > 1 or n_previous > 1 or (n_active + n_previous) > 2:
            print("FAIL retirement rule for %s: %s" % (fw, items)); bad += 1
        elif n_active == 0 and n_previous > 0:
            print("FAIL %s has previous but no active moving release" % fw); bad += 1


def resolve_default(default, rel_path, profiles):
    if default is None:
        return None
    for rule in default["select"]:
        if glob_match(rel_path, rule["match"]):
            return rule["profile"]
    return None


def main():
    global bad
    if not refs_dir.is_dir():
        print("FAIL references/ missing"); sys.exit(1)
    profiles, default = load_profiles()
    if default is None:
        print("FAIL references/default.yaml missing or invalid"); bad += 1
    else:
        for rule in default["select"]:
            pid = rule["profile"]
            if pid not in profiles:
                print("FAIL default rule %r points to unknown profile %s" % (rule["match"], pid)); bad += 1
            elif profiles[pid]["status"] == "retired":
                print("FAIL default rule %r points to retired profile %s" % (rule["match"], pid)); bad += 1
    retirement_ok(profiles)

    goldens = sorted((root / "examples").rglob("*.yaml"))
    for path in goldens:
        rel = str(path.relative_to(root))
        pid = resolve_default(default, rel, profiles) if default else None
        if pid is None:
            print("FAIL %s: no default.yaml rule matched" % rel); bad += 1
        elif pid not in profiles:
            print("FAIL %s: resolved profile %s is undeclared" % (rel, pid)); bad += 1
        elif profiles[pid]["status"] == "retired":
            print("FAIL %s: resolved profile %s is retired" % (rel, pid)); bad += 1

    # CIP-000B gate: named categories must be valid; explicit overrides need a rationale.
    # Plain numeric tolerances inherited from pre-CIP-000E goldens remain acceptable.
    valid_cats = {"A", "B", "C", "D"}
    for path in goldens:
        doc = yaml.safe_load(path.read_text())
        ref = doc.get("x-reference")
        if not isinstance(ref, dict):
            continue
        for key, block in ref.items():
            if key in ("Xnew", "frozen_eps") or not isinstance(block, dict):
                continue
            tol = block.get("tolerance")
            if not isinstance(tol, dict):
                continue
            cat = tol.get("category")
            if cat is not None and cat not in valid_cats:
                print("FAIL %s x-reference.%s.tolerance.category %r not in %s"
                      % (path.relative_to(root), key, cat, sorted(valid_cats))); bad += 1
            if tol.get("override") and not tol.get("rationale"):
                print("FAIL %s x-reference.%s.tolerance: override needs rationale"
                      % (path.relative_to(root), key)); bad += 1

    print("reference profiles: %d profiles, %s" % (len(profiles), "FAIL" if bad else "ok"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
