---
id: "2026-12-28_nan-passes-comparisons"
title: "A NaN gradient is reported as a match"
status: "Completed"
priority: "High"
created: "2026-12-28"
last_updated: "2026-12-28"
category: "bugs"
related_cips: ["0005", "0011"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- conformance
- gradients
---

# Task: A NaN gradient is reported as a match

## Description

`gradient_deviation` in `python/gp_scuderia/cli/benchmarks.py` keeps a running
`max(worst, deviation)`. In Python `max(0.0, nan)` is `0.0`, so a framework that returns NaN for a
gradient has a deviation of 0 and passes `compare` and the gradient benchmarks.

The same fault, either `max()` dropping a NaN or `nan > limit` being false, is in:

- `check_properties`: a NaN log likelihood passes the DTCVar bound and monotonicity checks
- `oracle_gradient` and `latent_reference`: the guards on GPy's own numbers when references are generated
- `scripts/check_laplace_independent.py`, `scripts/conformance_gpc.py` and `scripts/check_inla_hyperparameters.py`

Log likelihoods, predictions, `bound` and `psi` are compared with `deviation <= tolerance`, which is
false for NaN, so they already fail correctly.

## Acceptance Criteria

- [x] A NaN or infinite gradient entry is a mismatch in `compare` and the benchmarks, and the reason names the parameter
- [x] A NaN log likelihood fails the sparse property checks
- [x] The generation guards refuse NaN
- [x] The three check scripts fail on NaN
- [x] Negative tests for `compare`, `gradient_deviation`, the property checks and the generation guards fail before the fix

## Related

- CIP: 0005, 0011

## Progress Updates

### 2026-12-28

Task created. Found while writing the reference agreement check for CIP-0012.

Completed. The new tests failed before the fix. The Laplace and INLA scripts were run on altered
goldens and reject NaN. `conformance_gpc.py` has the same one-line change as the Laplace script, but
was not run because GPc was not installed.
