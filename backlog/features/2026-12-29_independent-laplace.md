---
id: "2026-12-29_independent-laplace"
title: "independent@laplace references for the Laplace goldens"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0012", "000B"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_reference-agreement-check"]
tags:
- backlog
- references
- laplace
---

# Task: independent@laplace references for the Laplace goldens

## Description

`laplace_bernoulli` and `laplace_poisson` hold only GPy's numbers. `scripts/check_laplace_independent.py` already
calculates them in NumPy and compares them in CI, but `compare` cannot select its values. Store them as
`independent@laplace` records. CIP-0012, section 3 and step 2.

## Acceptance Criteria

- [ ] `references/independent-laplace.yaml` declares the profile, with its generator and versions
- [ ] Both goldens have an `independent@laplace` record in the YAML and the JSON twin, with latent moments
- [ ] The agreement check passes
- [ ] `check_laplace_independent.py` recomputes the values and compares them with both the stored record and the `gpy@1.16.0` record
- [ ] The import check covers this code

## Implementation Notes

- The script compares with the default profile through `select_reference`. Name the profiles explicitly, so that it does
  not end up comparing the calculation with itself when defaults change.
- It runs its checks on import, so the calculation needs to be callable without them.
- It agreed with the GPy records to about 2e-8 on 2026-12-29, against tolerances of 1e-6.
- The import check comes from 2026-12-29_independent-dense-exact. Whichever task lands second extends it.

## Related

- CIP: 0012, 000B
- Backlog: 2026-12-29_reference-agreement-check

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
