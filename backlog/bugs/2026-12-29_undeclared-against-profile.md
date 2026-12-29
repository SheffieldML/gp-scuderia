---
id: "2026-12-29_undeclared-against-profile"
title: "compare accepts an undeclared --against profile"
status: "Completed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "bugs"
related_cips: ["0012", "000E"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- conformance
- references
---

# Task: compare accepts an undeclared --against profile

## Description

`compare gpy --against gpy@1.61.0` skips all 22 goldens and exits 0, so a mistyped profile in a CI job looks like
a pass. CIP-0012, step 1.

## Acceptance Criteria

- [x] `--against` with a profile that `references/` does not declare exits non-zero before any framework runs, and lists the declared profiles
- [x] A declared profile that some goldens lack still skips those goldens, with the same message and exit code as now
- [x] A run that compares no golden at all exits non-zero, and says so
- [x] `scripts/check_compare.py` covers both, and the new test fails before the fix

## Implementation Notes

- `load_profiles` is already called in `compare.py`, before the goldens are resolved. `pins` and `make_references.py`
  have the same check and message to follow.
- A retired profile is declared. Decide whether it is accepted, and test the choice.
- Independent of the other CIP-0012 tasks, so it can go first in its own PR.

## Related

- CIP: 0012, 000E

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.

Implemented. `compare` checks the profile before it plans any task, with the same message as `pins`. The new
tests failed before the fix. A retired profile is accepted, because it is declared and goldens may still hold its
records. `compare gpy` gives the same counts as before under GPy 1.13.2 and 1.16.0, each against its own profile,
and under 1.16.0 with no `--against`.

A second case had the same effect: a declared profile that none of the compared goldens holds, such as
`independent@quadrature`, compared nothing and exited 0. `compare` now prints `FAIL nothing was compared` and exits 1
when no golden was compared, whether they were skipped or refused. It still writes the report. With no `--against`,
every declared framework supports at least one golden, so no default run is affected.
