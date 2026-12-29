---
id: "2026-12-29_independent-dense-exact"
title: "independent@dense references for the exact GP goldens"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0012", "000B", "000E"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_reference-agreement-check"]
tags:
- backlog
- references
---

# Task: independent@dense references for the exact GP goldens

## Description

Five exact GP goldens hold only GPy's numbers: `ftc_rbf_white`, `ftc_prod_matern52`, `ftc_standardize`, `ftc_icm`
and `ftc_lcm`. Add the `independent@dense` profile, and records for these from the textbook formulae in NumPy.
This task sets up the profile, generator and import rule that the other independent references use.
CIP-0012, sections 3 to 5 and step 2.

## Acceptance Criteria

- [ ] `references/independent-dense.yaml` declares the profile, with its generator and NumPy and SciPy versions
- [ ] The five goldens have an `independent@dense` record in the YAML and the JSON twin, and other records are unchanged
- [ ] Each record gives its jitter, in the form the GPy adapter reads
- [ ] `ftc_rbf_white`, `ftc_prod_matern52` and `ftc_standardize` store gradients, which agree with finite differences
- [ ] Tolerances are set under CIP-000B, with the category stated
- [ ] The agreement check passes
- [ ] A check in CI fails if an adapter imports the reference code, or if the reference code imports an adapter or `gp_scuderia.linear_basis`
- [ ] A check in CI recomputes the records, and fails if a stored value has changed

## Implementation Notes

- **Gradients matter for selection.** Those three goldens store a GPy 1.16.0 gradient, and `compare` checks a
  gradient only when the selected record has one. Without it here, `compare gpy` would stop checking gradients
  once selection changes, with no message.
- **Jitter.** The GPy adapter takes its jitter from the selected record. Use the convention of `gpy@1.16.0`, which is
  none in exact inference. GPy 1.13.2 cannot apply that, so it refuses these goldens, as it does against `gpy@1.16.0`.
- `scripts/make_references.py` imports the GPy adapter, so the independent code needs its own generator.
- `scripts/check_loader_isolation.py` already checks imports by parsing the source, and may be a base for the import rule.
- `ftc_icm` and `ftc_lcm` need mixed noise and coregionalisation. `ftc_standardize` reports log p(y) on the original
  scale.

## Related

- CIP: 0012, 000B, 000E
- Backlog: 2026-12-29_reference-agreement-check

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
