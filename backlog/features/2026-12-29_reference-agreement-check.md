---
id: "2026-12-29_reference-agreement-check"
title: "Check that the reference records in a golden agree"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0012", "000B", "000E"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- references
- conformance
---

# Task: Check that the reference records in a golden agree

## Description

A golden may hold records from several profiles, and nothing compares them. `scripts/check_reference_profiles.py`
should do so, with no framework installed, so that a wrong new record is found when it is added.
CIP-0012, section 4 and step 1.

## Acceptance Criteria

- [ ] Every pair of records in a golden is compared on each quantity that both hold, including gradients, bound and psi statistics
- [ ] A difference beyond the smaller of the two tolerances fails, and the message gives the golden, profiles, quantity, difference and limit
- [ ] NaN, infinity and a shape mismatch fail
- [ ] A record altered beyond its tolerance fails the check, in a test
- [ ] All current goldens pass with no tolerance changed
- [ ] A real disagreement can be recorded as a known issue with an upstream link, and is limited to the quantity it names

## Implementation Notes

- Checked on 2026-12-29: eleven goldens hold two records, GPy 1.13.2 and 1.16.0, and all agree within tolerance on the
  likelihood or bound and the predictions. The check should pass as soon as it is added.
- Records may use different jitters. The closest to its limit is the log likelihood of `dtcvar_ard_data`, which
  differs by 4.1e-5 between the two GPy profiles, against 1e-4.
- `latent_mean` and `latent_var` fall back to the `mean` and `var` tolerances, as in `compare.py`. Gradients use
  `gradient_deviation`, which takes a relative and an absolute tolerance.

## Related

- CIP: 0012, 000B, 000E

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
