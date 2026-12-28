---
id: "2026-12-29_readme-default-reference"
title: "README names the wrong default reference profile"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "documentation"
related_cips: ["000E"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- documentation
- references
---

# Task: README names the wrong default reference profile

## Description

The framework table in `README.md` gives `gpy@1.13.2` as the default reference profile. `references/default.yaml`
selects `gpy@1.16.0` for the goldens that use GPy, and other profiles for the rest.

This affects anyone following the README. With GPy 1.13.2 installed, `compare gpy` exits 1: it refuses
`ftc_icm`, `ftc_lcm`, `ftc_prod_matern52`, `ftc_rbf_white` and `ftc_standardize`, because that release adds 1e-8
to the noise variance and cannot be told not to. With GPy 1.16.0 all 18 goldens that it compares match.

## Acceptance Criteria

- [ ] The README names `gpy@1.16.0` as the default for GPy-derived goldens, and points to `references/default.yaml` for the others
- [ ] It says that GPy 1.13.2 must be compared with `--against gpy@1.13.2`
- [ ] The other mentions of a default profile in `README.md` and `docs/` agree with `references/default.yaml`

## Implementation Notes

Text only. Benchmarks take their reference from whichever GPy generated them, so mentions of 1.13.2 in
`docs/benchmarks.md` may be correct as they stand.

## Related

- CIP: 000E
- Documentation: `README.md`, `references/default.yaml`

## Progress Updates

### 2026-12-29

Task created.
