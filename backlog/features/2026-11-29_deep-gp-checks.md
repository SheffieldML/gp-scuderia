---
id: "2026-11-29_deep-gp-checks"
title: "Deep GP checks 2, 3, 4 and 5"
status: "Proposed"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0008"]
owner: "Neil Lawrence"
dependencies: ["2026-11-29_deep-gp-gpytorch-gpflux", "2026-11-29_deep-gp-tier-and-ci"]
tags:
- backlog
- cip0008
---

# Task: Deep GP checks 2, 3, 4 and 5

## Description

Implement `deep_elbo_mc_agreement` (four combined standard errors over R seeds, same-bound frameworks only), `deep_frozen_noise` as an optional operation, `deep_prediction`, and per-framework gradient self-consistency against finite differences with common random numbers.

## Acceptance Criteria

- [ ] Check 2 compares only frameworks whose bounds are the same quantity
- [ ] Check 3 is optional and does not penalise frameworks that lack it
- [ ] Check 4 includes PyDeepGP
- [ ] Check 5 is reported per framework, not as agreement

## Related

- CIP: 0008 (gp-scuderia), step 6

## Progress Updates

### 2026-11-29
Created from the accepted CIP-0008.
