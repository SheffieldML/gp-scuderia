---
id: "2026-11-29_deep-gp-tier-and-ci"
title: "Benchmark tier support and the deep CI workflow"
status: "Completed"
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

- [x] Loader reads `tier` and `requires`
- [x] Deep cases run only in the `deep` workflow
- [x] A deep benchmark with no stated Monte Carlo handling is refused

## Related

- CIP: 0008 (gp-scuderia), step 3

## Progress Updates

### 2026-11-29
Created from the accepted CIP-0008.

### 2026-11-29 (later)
Step 3 implemented. `scripts/benchmarks.py` reads `tier` and `requires`, refuses a deep benchmark without a stated Monte Carlo handling, and keeps deep cases out of the `pr` and `scheduled` tiers. `scripts/frameworks.py` validates the `models` key against the registry. `scripts/ci_matrix.py --models` selects frameworks by model. `scripts/check_tiers.py` (job `tier-admission` in `conformance.yml`) checks admission, membership and gaps. `.github/workflows/deep.yml` runs weekly and on dispatch; its matrix is empty until a framework declares `models: [deep_gp]`, and the framework job is skipped in that case. The deep workflow has not run on GitHub yet, and no deep benchmark exists until step 4.
