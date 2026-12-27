---
id: "2026-12-27_profile-jitter-convention"
title: "Reference profile does not supply the jitter convention"
status: "In Progress"
priority: "High"
created: "2026-12-27"
last_updated: "2026-12-27"
category: "bugs"
related_cips: ["0011", "000E"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- oracle
- references
---

# Task: Reference profile does not supply the jitter convention

## Description

`gpy_adapter._oracle_jitter_from_doc` returns the jitters of the first profile stored in
a golden. Every two-profile golden lists `gpy@1.13.2` first, so those jitters apply
whichever profile is compared or generated.

`make_references.py` calls the adapter on the same document. The stored `gpy@1.16.0`
numbers were therefore computed with exact jitter 1e-8 and VarDTC Kuu jitter 1e-8, while
their provenance records 0 and 1e-6. Generation and comparison share the fault, so
`compare.py gpy --against gpy@1.16.0` still reports a deviation of exactly 0.

Recomputing with the recorded jitters moves the sparse (DTCVar) log likelihoods by up to
4.1e-5 against a tolerance of 1e-4, and the exact models by up to 6e-8. FITC and Laplace
do not move.

## Acceptance Criteria

- [ ] The selected profile supplies the jitters in `compare.py`
- [ ] `make_references.py` computes a profile without reading another profile's record
- [ ] `gpy@1.16.0` numbers regenerated in the pinned environment; `gpy@1.13.2` unchanged
- [ ] `conformance_gpy.py` runs under GPy 1.16.0 in CI, which would have caught this

## Related

- CIP: 0011, 000E

## Progress Updates

### 2026-12-27

Found while adding gradients to the goldens for CIP-0011.

The adapter now uses a profile's jitters only when that profile is the one being compared, or
the installed GPy's own. `gpy@1.16.0` was regenerated with GPy 1.16.0, NumPy 2.4.6 and SciPy
1.17.1 because the old numbers did not match their recorded provenance, not to follow new
output. Seven goldens move, all within tolerance. Regenerating `gpy@1.13.2` leaves its numbers
unchanged.

`conformance_gpy.py` had never run under GPy 1.16.0. It crashed in the linear-basis path, where
NumPy 2 refuses `float()` of a size-1 array. Fixed in the adapter, and added to CI.
