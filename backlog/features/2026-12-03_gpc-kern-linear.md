---
id: "2026-12-03_gpc-kern-linear"
title: "GPc: enable kern.linear and linear-basis goldens"
status: "Completed"
priority: "High"
created: "2026-12-03"
last_updated: "2026-12-03"
category: "features"
related_cips: ["0009", "0001"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_linear-basis-adapters"]
tags:
- backlog
- cip0009
- adapters
- gpc
---

# Task: GPc kern.linear enablement

## Description

GPc `CInterchange` now reads and exports `kern.linear` (`CLinKern`) and rewrites
`mean.linear_basis` in the same cases as `gp_scuderia.kernel_form` (GPc branch
`cip0016-bayesian-gplvm`, CIP-0016). Once that lands on GPc `main`, this repo still
refuses those documents in the Python adapter and still omits `linear` from the
framework declaration.

Drop the temporary refusals and declare the capability so `compare.py gpc` runs
the realisable linear goldens.

## Acceptance Criteria

- [x] `python/gp_scuderia/gpc_adapter.py` no longer raises
      `UnsupportedByFramework("… no kern.linear yet")` for shallow or deep
      documents that contain `kern.linear` (keep the `kernel_form` rewrite for
      `mean.linear_basis`)
- [x] `frameworks/gpc.yaml` lists `linear` under `capabilities.kernels`
- [x] `tests/expected_refusals.yaml`: remove `ftc_linear_gaussian_prior_diag`
      from the `gpc` list (it matches once `kern.linear` is live;
      `ftc_linear_intercept_fixed` is already absent — it rewrites to
      `mean.constant` with no linear leaf). Leave the non-kernel-form linear
      goldens (`ftc_linear_fixed`, `ftc_linear_flat_prior`,
      `ftc_linear_gaussian_prior`, `ftc_linear_profiled`,
      `ftc_linear_quadratic_profiled`)
- [x] `scripts/check_framework_files.py` and `compare.py gpc` pass on a GPc
      install that includes the `kern.linear` reader
- [x] Registry `kern.linear` / GPc entry: set `verified: true` (or
      `verified_in: [gpc]`) once the goldens match

## Implementation Notes

- Depends on GPc merging `cip0016-kern-linear` (or equivalent). Do not flip the
  refusal snapshot until that reader is what `compare.py` loads.
- `ftc_linear_gaussian_prior` stays refused: its prior covariance is not the
  equal-diagonal linear form `kernel_form` accepts.
- Closing the last open box on
  `2026-11-28_linear-basis-adapters` (`frameworks/*.yaml` declarations updated
  only for tested modes) for GPc.

## Related

- CIP: 0009 (gp-scuderia), 0001
- GPc: CIP-0016 (`kern.linear` / `mean.linear_basis` rewrite)
- Backlog: `2026-11-28_linear-basis-adapters`

## Progress Updates

### 2026-12-03

Task created. GPc reader/export and `testInterchange` goldens already pass on
branch `cip0016-bayesian-gplvm`; this task is the gp-scuderia side once that merges.

### 2026-12-03 (complete)

Enabled after GPc CIP-0016 `kern.linear` landed on `main` (#200).
