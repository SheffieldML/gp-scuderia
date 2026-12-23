#!/usr/bin/env python3
"""Migrate legacy flat x-reference blocks to x-query + structured x-reference (CIP-000E).

Usage: python scripts/migrate_x_reference.py [--dry-run]

Chooses the profile id from references/default.yaml. Rewrites YAML and JSON twins.
Leaves already-structured goldens untouched.
"""
import argparse
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
from gp_scuderia import load, dump, to_json_twin
from gp_scuderia.references import (
    is_structured_reference, load_profiles, resolve_profile,
)

QUERY_KEYS = ("Xnew", "frozen_eps")


def migrate_doc(doc, profile_id):
    ref = doc.get("x-reference")
    if not isinstance(ref, dict) or is_structured_reference(ref):
        return False
    query = dict(doc.get("x-query") or {})
    for k in QUERY_KEYS:
        if k in ref and k not in query:
            query[k] = ref[k]
    record = {k: v for k, v in ref.items() if k not in QUERY_KEYS}
    # Promote free-text oracle into a structured object when possible.
    profiles, _ = load_profiles(root)
    profile = profiles.get(profile_id, {})
    oracle = record.get("oracle")
    if not isinstance(oracle, dict):
        base = dict(profile.get("oracle") or {})
        if isinstance(oracle, str):
            base["label"] = oracle
        if "oracle_jitter" in record:
            base["jitter"] = record.pop("oracle_jitter")
        if "oracle_features" in record:
            base["features"] = record.pop("oracle_features")
        base["profile"] = profile_id
        record["oracle"] = base
    elif "profile" not in oracle:
        record["oracle"] = {**oracle, "profile": profile_id}
    doc["x-query"] = query
    doc["x-reference"] = {profile_id: record}
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    changed = 0
    for path in sorted((root / "examples").rglob("*.yaml")):
        rel = str(path.relative_to(root))
        doc = load(path)
        try:
            pid = resolve_profile(rel, root=root)
        except KeyError as e:
            print("SKIP %s: %s" % (rel, e)); continue
        if not migrate_doc(doc, pid):
            print("ok   %s (already structured or no x-reference)" % rel); continue
        print("MIG  %s -> %s" % (rel, pid))
        changed += 1
        if not a.dry_run:
            dump(doc, path)
            twin = path.with_suffix(".json")
            if twin.exists() or True:
                to_json_twin(path)
    print("migrated %d goldens%s" % (changed, " (dry-run)" if a.dry_run else ""))
    sys.exit(0)


if __name__ == "__main__":
    main()
