"""Load and resolve named reference profiles (CIP-000E)."""
import fnmatch
import pathlib
import re

import yaml

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def references_dir(root=None):
    return pathlib.Path(root or _ROOT) / "references"


def glob_match(path, pattern):
    """fnmatch with `**` spanning path separators (as in references/default.yaml).

    `**/` matches zero or more directories, so `examples/**/*.yaml` includes
    `examples/ftc_rbf_white.yaml`.
    """
    path = str(path).replace("\\", "/")
    pattern = pattern.replace("\\", "/")
    if "**" not in pattern:
        return fnmatch.fnmatch(path, pattern)
    parts, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    return re.fullmatch("".join(parts), path) is not None


def load_profiles(root=None):
    """Return ({profile_id: doc}, default_doc_or_None).

    If two files declare the same id, a non-retired profile wins over a retired
    alias (so a deprecated filename can keep a retired stub without shadowing).
    """
    profiles, default = {}, None
    for path in sorted(references_dir(root).glob("*.yaml")):
        doc = yaml.safe_load(path.read_text()) or {}
        if doc.get("id") == "default":
            default = doc
            continue
        pid = doc.get("id")
        if not pid:
            continue
        prev = profiles.get(pid)
        if prev is not None:
            if prev.get("status") != "retired" and doc.get("status") == "retired":
                continue
            if prev.get("status") == "retired" and doc.get("status") != "retired":
                profiles[pid] = doc
                continue
            raise ValueError("duplicate reference profile id %s (%s)" % (pid, path.name))
        profiles[pid] = doc
    return profiles, default


def resolve_profile(rel_path, root=None, against=None):
    """Resolve the reference profile id for a golden path.

    `against` overrides the default.yaml mapping when provided.
    """
    if against:
        return against
    profiles, default = load_profiles(root)
    if default is None:
        raise FileNotFoundError("references/default.yaml is missing")
    rel = str(rel_path).replace("\\", "/")
    for rule in default["select"]:
        if glob_match(rel, rule["match"]):
            pid = rule["profile"]
            if pid not in profiles:
                raise KeyError("default.yaml selected undeclared profile %s for %s" % (pid, rel))
            return pid
    raise KeyError("no references/default.yaml rule matched %s" % rel)


def is_structured_reference(ref):
    """True when x-reference is a mapping from profile id to records (CIP-000E)."""
    if not isinstance(ref, dict) or not ref:
        return False
    if "oracle" in ref and not isinstance(ref.get("oracle"), dict):
        return False
    # Structured when at least one value is a dict carrying oracle/log_likelihood/elbo/tolerance.
    for key, val in ref.items():
        if key in ("Xnew", "frozen_eps"):
            continue
        if isinstance(val, dict) and (
            "oracle" in val or "log_likelihood" in val or "elbo" in val or "tolerance" in val
        ):
            return True
    return False


def select_reference(doc, profile_id=None, golden_rel=None, root=None):
    """Return (profile_id, reference_record, query_dict) for a golden document.

    Supports legacy flat x-reference blocks during migration.
    """
    ref = doc.get("x-reference") or {}
    query = dict(doc.get("x-query") or {})
    if "Xnew" not in query and "Xnew" in ref:
        query["Xnew"] = ref["Xnew"]
    if "frozen_eps" not in query and "frozen_eps" in ref:
        query["frozen_eps"] = ref["frozen_eps"]

    if not is_structured_reference(ref):
        # Legacy flat block: treat as the resolved profile's record.
        pid = profile_id or (resolve_profile(golden_rel, root=root) if golden_rel else "legacy")
        return pid, ref, query

    pid = profile_id or (resolve_profile(golden_rel, root=root) if golden_rel else None)
    if pid is None:
        raise KeyError("structured x-reference needs --against or a default.yaml match")
    if pid not in ref:
        raise KeyError("golden has no x-reference entry for profile %s" % pid)
    return pid, ref[pid], query


def with_only_profile(doc, profile_id):
    """Copy of doc whose x-reference holds only profile_id's record (CIP-0011).

    A runner may read conventions such as jitter from the golden, so it must not see another
    profile's record. Legacy flat blocks are returned unchanged.
    """
    ref = doc.get("x-reference") or {}
    if not is_structured_reference(ref):
        return doc
    keep = {k: v for k, v in ref.items() if k in ("Xnew", "frozen_eps") or k == profile_id}
    return {**doc, "x-reference": keep}


def any_reference_record(doc):
    """Return one numeric reference record (legacy flat or first structured entry).

    Used by stubs and harnesses that only need *a* record's numbers, not a named profile.
    """
    ref = doc.get("x-reference") or {}
    if not is_structured_reference(ref):
        return ref
    for key, val in ref.items():
        if key in ("Xnew", "frozen_eps") or not isinstance(val, dict):
            continue
        if "log_likelihood" in val or "elbo" in val or "bound_without_kl" in val:
            return val
    raise KeyError("no numeric x-reference record in document")
