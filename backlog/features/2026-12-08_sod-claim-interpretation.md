---
id: "2026-12-08_sod-claim-interpretation"
title: "Interpret CWM SoD claim on first-wave bake-off results"
status: "Completed"
priority: "Medium"
created: "2026-12-08"
last_updated: "2026-12-08"
category: "features"
related_cips: ["000F", "0004"]
owner: "Neil Lawrence"
dependencies: ["2026-12-08_sod-fitc-bakeoff-driver"]
tags:
- backlog
- cip000F
- benchmarks
---

# Task: Interpret CWM SoD claim on first-wave bake-off results

## Description

After the GPy bake-off driver has produced first-wave curves, judge CIP-000F's success criterion: whether SoD or Hybrid Pareto-dominates FITC on hyperparameter-learning time versus test NLPD/MSLL for most of the *m*-grid, while allowing FITC to win at fixed test-time budget (as in Chalupka, Williams and Murray 2013). Record the finding in the CIP (and briefly in docs if useful) before starting multi-framework Slice 2.

## Acceptance Criteria

- [x] First-wave runs completed and summarised (tables or plots of error vs time).
- [x] Explicit yes / no / mixed verdict on the SoD claim for these tasks and modern GPy.
- [x] CIP-000F progress update (and CIP-0004 note if the A2 baseline design should change).
- [x] Pause recorded before Slice 2 / training-protocol migration.

## Related

- CIP: 000F
- CIP: 0004
- Depends on: `2026-12-08_sod-fitc-bakeoff-driver`

## Progress Updates

### 2026-12-08
Created after CIP-000F was Accepted.

### 2026-12-08 (interpretation)
Full first-wave run finished: `results/bakeoff_sod_fitc.json` / `.csv`, 162 rows (3 tasks × 3 methods × 6 *m* × 3 seeds), exit 0, wall clock ≈ 13 min on this machine.

**Verdict: yes on the training-time axis, led by Hybrid; FITC still wins equal-*m* and the largest FITC budgets.**

- **Equal *m*:** FITC has the best median NLPD in all 18 (task, *m*) cells. Hybrid closes most of the gap as *m* grows; pure SoD lags.
- **Time-matched (best SoD/Hybrid with train time ≤ median FITC train time at that *m*):** SoD/Hybrid better on 13/18 cells; FITC better or essentially tied on the remaining 5 (typically FITC at *m* ≥ 64–512 on `standin_d8`, and FITC at *m* = 512 on the synthetics). Larger-*m* Hybrid (or SoD on `synth_d8`) spends FITC's wall clock more effectively than equal-*m* FITC.
- **Test time per point:** same order of magnitude across methods at fixed *m*; not decisive here. CWM's "FITC can win at test-time budget" is not contradicted, but this grid does not stress large-*n* predict cost.
- **CIP-0004:** keep SoD and Hybrid as mandatory A2 baselines; treat **Hybrid as the primary Pareto arm** for training-time comparisons (SoD alone understates the dumb-baseline case).

Pause before Slice 2: do not start multi-framework / runner `fit` migration until the training sub-CIP exists or an explicit deferral is filed.
