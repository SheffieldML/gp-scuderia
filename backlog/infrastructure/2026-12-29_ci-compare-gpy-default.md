---
id: "2026-12-29_ci-compare-gpy-default"
title: "Run compare gpy without --against in CI"
status: "Proposed"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "infrastructure"
related_cips: ["0012"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_ranked-reference-selection"]
tags:
- backlog
- ci
- conformance
---

# Task: Run compare gpy without --against in CI

## Description

CI compares GPy only with its own earlier numbers, through `--against gpy@1.13.2` and `--against gpy@1.16.0`. Once selection
excludes the subject, add a run with no `--against`, so that GPy is tested against other references on every push.
CIP-0012, step 5.

## Acceptance Criteria

- [ ] The oracle job runs `compare gpy` with no `--against`, under GPy 1.16.0
- [ ] The two existing `--against` runs stay
- [ ] The run is a separate column or entry in the report, and shows the profile used for each golden
- [ ] The number of goldens not compared is visible in the job output

## Implementation Notes

- Use `.venv-gpy116`. GPy 1.13.2 refuses the exact goldens at zero jitter, so the default run fails under it.
- Give it its own `--mode` and JSON file name, so that the report does not overwrite the pinned results.

## Related

- CIP: 0012
- Backlog: 2026-12-29_ranked-reference-selection
- Documentation: `.github/workflows/conformance.yml`

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
