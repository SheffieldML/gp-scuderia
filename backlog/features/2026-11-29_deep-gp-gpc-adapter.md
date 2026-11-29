---
id: "2026-11-29_deep-gp-gpc-adapter"
title: "GPc adapter and deep goldens"
status: "Proposed"
priority: "High"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0008"]
owner: "Neil Lawrence"
dependencies: ["2026-11-29_deep-gp-schema"]
tags:
- backlog
- cip0008
---

# Task: GPc adapter and deep goldens

## Description

GPc `CDeepGp` is the reference: it can express every field and supports frozen hidden-layer noise (`setFrozenEps`). Add `deep_one_layer.yaml` (check 1) and `deep_two_layer.yaml` with its frozen noise tensor. Depends on GPc interchange work (a GPc backlog task is needed).

## Acceptance Criteria

- [ ] `deep_one_layer` bound equals the dtcvar log likelihood
- [ ] `deep_two_layer` ELBO is deterministic under the frozen noise tensor
- [ ] GPc declares `models: [deep_gp]` only after check 1 passes

## Related

- CIP: 0008 (gp-scuderia), step 4

## Progress Updates

### 2026-11-29
Created from the accepted CIP-0008.
