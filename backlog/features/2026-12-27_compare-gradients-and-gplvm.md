---
id: "2026-12-27_compare-gradients-and-gplvm"
title: "Check gradients, bound and psi in compare"
status: "In Progress"
priority: "High"
created: "2026-12-27"
last_updated: "2026-12-27"
category: "features"
related_cips: ["0011", "000E"]
owner: "Neil Lawrence"
dependencies: ["2026-12-27_profile-jitter-convention"]
tags:
- backlog
- conformance
- gradients
---

# Task: Check gradients, bound and psi in compare

## Description

`compare.py` checks the log likelihood and predictions only, and never reads
`examples/latent/`. The `gpy@1.16.0` profile declares gradient, bound and psi as well.

## Acceptance Criteria

- [x] Gradients stored for every `gpy@1.16.0` golden inside the gradient contract, checked against finite differences
- [x] `compare.py` checks them for frameworks that declare `gradient`
- [x] `compare.py` checks `bound` and `psi` on `examples/latent/` for frameworks that declare them
- [x] A wrong gradient makes `compare.py` fail (negative test)

## Related

- CIP: 0011, 000E

## Progress Updates

### 2026-12-27

Task created from CIP-0011 Section 5.

Seven goldens store gradients: six regression goldens (exact, DTCVar and FITC) and the GPLVM. The coregionalized and Laplace goldens are outside the gradient contract. A framework other than the
reference's own may refuse a gradient; the refusal is recorded. `scripts/check_compare.py` is
the negative test.

`scripts/report.py` crashed on `skipped` rows, which `--against` has produced since CIP-000E.
CI piped it to `tee`, so the job passed with no report. Both are fixed.
