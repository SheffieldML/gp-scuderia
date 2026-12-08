---
id: "2026-12-08_sod-fitc-bakeoff-driver"
title: "GPy SoD / FITC / Hybrid bake-off driver"
status: "Completed"
priority: "High"
created: "2026-12-08"
last_updated: "2026-12-08"
category: "features"
related_cips: ["000F", "0004"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- cip000F
- benchmarks
- training
---

# Task: GPy SoD / FITC / Hybrid bake-off driver

## Description

Implement CIP-000F Slice 1: a GPy-local driver (e.g. `scripts/bakeoff_sod_fitc.py`) that recreates a Chalupka–Williams–Murray-style trained comparison of Subset of Data (SoD), FITC, and Hybrid (SoD-trained hypers → FITC predict) without extending the runner `fit` contract.

The driver builds seeded train/test arrays, sweeps subset / inducing size *m*, optimises type-II ML under each method, records hyperparameter-learning time and per-point test time, scores SMSE, MSLL, NLPD and RMSE, writes a long-table JSON/CSV, and optionally dumps fitted models as wire YAML for later audit.

## Acceptance Criteria

- [x] `scripts/bakeoff_sod_fitc.py` (or equivalent) runs SoD, FITC and Hybrid over an *m* grid on the CIP-000F first-wave tasks (two synthetic + one real stand-in).
- [x] Shared seeded initialisation, random subset / inducing indices, float64, recorded optimiser budget.
- [x] Output long-table includes method, *m*, seed, SMSE, MSLL, NLPD, RMSE, hyperparameter-learning seconds, test seconds per point.
- [x] Optional fitted wire YAML dumps validate against `schemas/model.schema.json`.
- [x] Tiny smoke mode with deterministic seeds for quick local checks.
- [x] Does **not** add `fit` to `schemas/task.schema.json` (deferred to the training sub-CIP).

## Implementation Notes

- Use the project GPy environment (e.g. `.venv-gpy`), not a normative multi-framework runner loop.
- SoD: exact GP on *m* training rows. FITC: full *n* with `inducing_inputs` = same *m* rows. Hybrid: copy SoD kernel/likelihood params into FITC; one FITC precompute; no further hyper search in Slice 1.
- Timing is informational; do not gate CI.

## Related

- CIP: 000F
- CIP: 0004 (A2 SoD/Hybrid baselines)

## Progress Updates

### 2026-12-08
Created after CIP-000F was Accepted.

### 2026-12-08
Status → In Progress. Added `scripts/bakeoff_sod_fitc.py` (SoD / FITC / Hybrid, smoke + full grids, JSON/CSV out, optional wire dumps).

### 2026-12-08
Smoke run succeeded (18 rows). Status → Completed. Docs and SoD-claim interpretation remain separate tasks.
