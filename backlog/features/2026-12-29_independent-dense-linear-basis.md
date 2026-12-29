---
id: "2026-12-29_independent-dense-linear-basis"
title: "Second reference for the linear-basis goldens"
status: "Proposed"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0012", "0009"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_independent-dense-exact"]
tags:
- backlog
- references
- linear-basis
---

# Task: Second reference for the linear-basis goldens

## Description

For `ftc_linear_profiled`, `ftc_linear_quadratic_profiled`, `ftc_linear_flat_prior`, `ftc_linear_gaussian_prior` and
`ftc_linear_gaussian_prior_diag`, the GPy adapter calls `gp_scuderia.linear_basis.reference`, which also generated their
only record. Add `independent@dense` records by a different route, so that the agreement check tests that algebra.
CIP-0012, section 5 and step 2.

## Acceptance Criteria

- [ ] The five goldens have an `independent@dense` record in the YAML and the JSON twin
- [ ] `gaussian_prior` uses a GP with covariance `K + F S0 F'` and mean `F m0`; `profiled` and `flat_prior` use the bordered system `[[Ky, F], [F', 0]]`
- [ ] The code does not import `gp_scuderia.linear_basis`, including for the basis columns
- [ ] The agreement check passes, and `independent@linear_basis` stays the default for these goldens
- [ ] With an error put into `linear_basis.reference` and its records regenerated, the agreement check fails, in a test

## Implementation Notes

- Tried on 2026-12-29: both routes reproduce the stored likelihood, mean and variance of all five to about 1e-14.
  That trial used the kernel and basis functions from `linear_basis.py`; the record must have its own.
- For `flat_prior`, the log determinant of the bordered matrix replaces that of `Ky`. `profiled` keeps `Ky`.
- `ftc_linear_gaussian_prior` matters most. Its prior covariance is correlated, and no framework checks it.

## Related

- CIP: 0012, 0009
- Backlog: 2026-12-29_independent-dense-exact

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
