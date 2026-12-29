---
id: "2026-12-29_independent-gplvm"
title: "Independent reference for the GPLVM golden, if feasible"
status: "Proposed"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0012", "0011"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_independent-dense-exact"]
tags:
- backlog
- references
- gplvm
---

# Task: Independent reference for the GPLVM golden, if feasible

## Description

`bgplvm_rbf_ard` holds only GPy's numbers. Try quadrature for the psi statistics, and NumPy for the bound that uses them.
If they do not reach the golden's tolerance, record why and leave it without a second reference.
CIP-0012, section 3 and step 2.

## Acceptance Criteria

- [ ] Either the golden has an independent record that passes the agreement check, or CIP-0012 states the accuracy reached and why there is none
- [ ] The bound is calculated from the independent psi statistics and not from GPy's
- [ ] The golden's tolerances are not widened
- [ ] If there is a record, it stores the gradient, or this task says why not and what check is lost

## Implementation Notes

- Tolerances are 1e-4 for the bound, 1e-10 for the KL term and 1e-8 for the psi statistics.
- The latent space has two dimensions and the kernel is ARD RBF, so the expectations separate by dimension and
  one-dimensional quadrature is enough.
- `scripts/check_latent_ops.py` checks psi by Monte Carlo, which is far short of 1e-8.
- Without a record, `compare gpy` will report this golden as not compared once selection changes.

## Related

- CIP: 0012, 0011
- Backlog: 2026-12-29_independent-dense-exact

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
