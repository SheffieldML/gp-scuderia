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

- [ ] Gradients stored for every `gpy@1.16.0` golden inside the gradient contract, checked against finite differences
- [ ] `compare.py` checks them for frameworks that declare `gradient`
- [ ] `compare.py` checks `bound` and `psi` on `examples/latent/` for frameworks that declare them
- [ ] A wrong gradient makes `compare.py` fail (negative test)

## Related

- CIP: 0011, 000E

## Progress Updates

### 2026-12-27

Task created from CIP-0011 Section 5.
