---
id: "2026-12-28_known-excuses-nan"
title: "A known entry excuses a NaN result"
status: "In Progress"
priority: "High"
created: "2026-12-28"
last_updated: "2026-12-28"
category: "bugs"
related_cips: ["0005", "0011"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- benchmarks
- conformance
---

# Task: A known entry excuses a NaN result

## Description

`apply_known` in `python/gp_scuderia/cli/benchmarks.py` turns any mismatch on a benchmark's `known`
list into `ok`, whatever its size. The property checks in `run` do the same. A NaN result is a
mismatch, so a framework that returns NaN for a listed case passes.

Found from GPc's CI, which compares GPyc with GPy 1.16.0. With NaN planted in GPc's sparse log
likelihood, `sparse_properties__dtcvar_16`, `size_accuracy__dtcvar_1000` and ten others were reported
as `ok known max dev/tol = nan`. Cases that are not listed failed correctly.

A `known` entry records an explained numerical difference between two conventions. NaN and infinity are
never that, so no entry should cover them.

## Acceptance Criteria

- [ ] A NaN or infinite result fails a listed case, `intermittent:` or not, and the reason says why
- [ ] The same holds for the property checks, including a NaN that is not the first violation
- [ ] A value the runner writes as JSON null is treated as NaN; a case that was not run is still skipped
- [ ] Finite known differences still pass, and no tolerance changes
- [ ] Tests fail before the fix, including one that goes through `run`

## Related

- CIP: 0005, 0011
- Backlog: 2026-12-28_nan-passes-comparisons, 2026-12-28_gpc-sparse-and-latent-benchmarks

## Progress Updates

### 2026-12-28

Task created.
