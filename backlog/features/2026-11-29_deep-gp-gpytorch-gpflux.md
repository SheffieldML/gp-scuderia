---
id: "2026-11-29_deep-gp-gpytorch-gpflux"
title: "GPyTorch and GPflux deep GP adapters"
status: "Proposed"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0008"]
owner: "Neil Lawrence"
dependencies: ["2026-11-29_deep-gp-gpc-adapter"]
tags:
- backlog
- cip0008
---

# Task: GPyTorch and GPflux deep GP adapters

## Description

Add adapters for GPyTorch `DeepGP` and GPflux on GPflow, same doubly stochastic bound family. Pin and confirm install against `ci/`. Each passes the one-layer reduction before declaring `deep_gp`.

## Acceptance Criteria

- [ ] Both adapters pass `deep_one_layer_is_sparse`
- [ ] Versions pinned in `ci/`

## Related

- CIP: 0008 (gp-scuderia), step 5

## Progress Updates

### 2026-11-29
Created from the accepted CIP-0008.
