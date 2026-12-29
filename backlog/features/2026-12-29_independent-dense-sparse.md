---
id: "2026-12-29_independent-dense-sparse"
title: "independent@dense references for the sparse and one-layer deep goldens"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0012", "000B"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_independent-dense-exact"]
tags:
- backlog
- references
- sparse
---

# Task: independent@dense references for the sparse and one-layer deep goldens

## Description

`dtcvar_ard_data`, `dtcvar_mean_constant`, `fitc_matern52` and `deep_one_layer` hold only GPy's numbers. Add
`independent@dense` records from the textbook DTCVar and FITC formulae, and from the NumPy calculation already in
`scripts/make_deep_goldens.py`. CIP-0012, section 3 and step 2.

## Acceptance Criteria

- [ ] The four goldens have an `independent@dense` record in the YAML and the JSON twin, and other records are unchanged
- [ ] Each sparse record states its `Kuu` jitter
- [ ] The three sparse goldens store gradients, which agree with finite differences
- [ ] The agreement check passes with no tolerance widened
- [ ] The import check and the recomputation check cover this code

## Implementation Notes

- Use the `gpy@1.16.0` jitters, 1e-6 on `Kuu` for both DTCVar and FITC, so that the records differ only in who calculated them.
- The formulae should be evaluated directly on the dense covariance (`Qff` plus the diagonal), not through the
  factorisations that GPy uses, so that a shared mistake is less likely.
- `make_deep_goldens.py` starts from the collapsed DTCVar golden and asserts agreement with GPy. The record needs the part
  that is NumPy only, taking `q` from the document and not from GPy.

## Related

- CIP: 0012, 000B
- Backlog: 2026-12-29_independent-dense-exact

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
