---
id: "2026-11-29_deep-gp-schema"
title: "Deep GP schema, registry and negative fixtures"
status: "Ready"
priority: "High"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0008"]
owner: "Neil Lawrence"
dependencies: ["2026-11-26_variational-and-mcmc"]
tags:
- backlog
- cip0008
---

# Task: Deep GP schema, registry and negative fixtures

## Description

Add `models.deep_gp` to the model schema and to the reserved registry section, with negative fixtures for each rule (layer widths, inducing inputs per layer, missing `variational` block).

## Acceptance Criteria

- [ ] Schema accepts a deep GP document that extends the `vi` block
- [ ] Reserved registry entry for `models.deep_gp`
- [ ] One negative fixture per rule, each rejected by `validate.py`

## Related

- CIP: 0008 (gp-scuderia), step 2

## Progress Updates

### 2026-11-29
Created from the accepted CIP-0008.
