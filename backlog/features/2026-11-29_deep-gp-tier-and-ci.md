---
id: "2026-11-29_deep-gp-tier-and-ci"
title: "Benchmark tier support and the deep CI workflow"
status: "Ready"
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

# Task: Benchmark tier support and the deep CI workflow

## Description

Add `tier: deep` and `requires: {models: [deep_gp]}` to the benchmark loader. Add a separate scheduled `deep` workflow so that flaky Monte Carlo failures do not block the main suite. Add the admission-rule check that every deep benchmark states its Monte Carlo handling.

## Acceptance Criteria

- [ ] Loader reads `tier` and `requires`
- [ ] Deep cases run only in the `deep` workflow
- [ ] A deep benchmark with no stated Monte Carlo handling is refused

## Related

- CIP: 0008 (gp-scuderia), step 3

## Progress Updates

### 2026-11-29
Created from the accepted CIP-0008.
