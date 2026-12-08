---
author: "Neil Lawrence"
created: "2026-12-07"
id: "000F"
last_updated: "2026-12-08"
status: "Accepted"
compressed: false
related_requirements: []
related_cips: ["0004", "0005"]
tags:
- cip
- benchmarks
- training
- sparse
- sod
- fitc
title: "CWM-style SoD bake-off: trained SoD vs FITC vs Hybrid (GPy first)"
---

# CIP-000F: CWM-style SoD bake-off (GPy first)

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted
- [x] In Progress
- [ ] Implemented
- [ ] Closed

## Summary

Chalupka, Williams and Murray (JMLR 2013) argued that, on a wall-clock budget for hyperparameter learning, the dumb Subset of Data (SoD) method often beats FITC, while FITC can still win at test time. CIP-0005 closed a fixed-parameter benchmark suite; that suite cannot test the claim. This CIP is the first **trained** evaluation under CIP-0004: recreate a CWM-style SoD / FITC / Hybrid error–time bake-off, starting with a GPy-only slice, then migrate onto the multi-framework training protocol once that sub-CIP exists.

It adds SoD and Hybrid as baselines alongside CIP-0004 family A2 (collapsed sparse regression), locks the metrics and protocol, and answers: *are they still right about SoD on a modern GPy stack?*

## Motivation

- **The SoD claim is the first trained question users ask.** "Should I just throw away data?" is more practical than matching full GPR at fixed inducing size *m*. CWM showed that equal-*m* comparisons favour FITC, while equal-*time* comparisons often favour SoD for hyperparameter learning.
- **CIP-0005 cannot answer it.** Fixed-parameter timing and sparse-property checks (`docs/benchmarks.md`) evaluate wire documents at stated parameters. They do not optimise hyperparameters or plot test error against training time.
- **CIP-0004 planned A2 without SoD.** Family A2 varies DTCVar and FITC with *M* and inducing placement, but has no SoD row. Without SoD, a sparse bake-off repeats the mistake CWM criticised: comparing approximations only to full GPR, not to the dumb baseline.
- **Wire already expresses the static pieces.** SoD is exact regression (`approximation: ftc`) on an *m*-row subset; FITC is `approximation: fitc` with `inducing_inputs`. Hybrid needs a two-stage protocol (SoD-trained hypers injected into FITC), which belongs in a bake-off driver until a general pipeline language exists.
- **Start narrow, then generalise.** A GPy-local fit loop can recreate the curves without waiting for the full runner `fit` contract. That contract remains owned by CIP-0004's training sub-CIP; this CIP migrates onto it rather than forking a second training API.

## Detailed Description

### Methods (first wave)

| Method | Training | Prediction | Wire expression |
|--------|----------|------------|-----------------|
| **SoD** | Type-II ML on an *m*-point subset under the exact GP marginal likelihood | Exact GP predict using the fitted subset model | `models.gp_regression`, `approximation: ftc`, `data` = *m* rows |
| **FITC** | Type-II ML on all *n* points under the FITC approximate marginal likelihood, inducing set of size *m* | FITC predict | `models.sparse_gp_regression`, `approximation: fitc`, `inducing_inputs` (*m*×*d*), full `data` |
| **Hybrid** | Type-II ML under SoD; copy kernel/likelihood parameters into FITC with the same inducing locations as the SoD subset | One FITC precompute, then FITC predict | Two documents linked by the bake-off protocol, not a single golden |

Inducing / subset selection for the first wave is a **random subset of training inputs** (CWM's practical default on non-trivial datasets). Farthest-point clustering remains optional for a later arm.

### Out of first wave

- Local GPR, conjugate gradients / domain decomposition, and IFGT (CWM §§4.1–4.2).
- DTCVar as a fourth method arm (already CIP-0004 A2); add only after SoD/FITC/Hybrid curves exist.
- Full multi-framework `fit` in the runner contract (training sub-CIP).
- CWM-scale *n* ≈ 30k as a PR cost; those sizes belong on a scheduled tier after the GPy proof.

### Metrics

Report both paper-faithful and CIP-0004 metrics:

| Metric | Role |
|--------|------|
| **SMSE** | CWM fidelity (standardised mean squared error) |
| **MSLL** | CWM fidelity (mean standardised log loss) |
| **NLPD** | CIP-0004 primary accuracy metric |
| **RMSE** | CIP-0004 secondary accuracy metric |
| **Hyperparameter-learning time** | Wall clock for the optimiser loop (CWM left-column plots) |
| **Test time per point** | Including predictive variances (CWM right-column plots) |

Coverage (95% interval) may be recorded when cheap; it is not required to judge the SoD claim.

### Protocol

1. **Shared init.** One seeded initial wire model per (task, method family, seed): SE-ARD kernel, Gaussian likelihood, shared initial lengthscales / variance / noise.
2. **Subset / inducing.** Draw *m* indices from the training set with a fixed seed; SoD uses those rows as `data`; FITC and Hybrid use the same rows as `inducing_inputs`.
3. **Optimise.** Maximise the method's (approximate) log marginal likelihood under a recorded iteration or time budget, whichever is reached first. Optimiser and budget are recorded with the run.
4. **Export.** Write fitted parameters (and inducing locations) back to a wire YAML for later oracle audit.
5. **Predict and score.** Evaluate on the held-out test set; compute SMSE, MSLL, NLPD, RMSE; record hyperparameter-learning time and per-point test time.
6. **Hybrid detail.** After SoD converges, inject kernel and likelihood parameters into a FITC model with *Z* = SoD subset; run FITC training/precompute once (no further hyperparameter search in the first wave); then predict.

Fairness for the GPy slice: float64, fixed seeds, one recorded machine/thread profile, wall-clock medians over a small number of subset draws (CWM used five). Timing never gates CI.

### Tasks (first wave)

- **Two synthetic tasks:** low input dimension and mid dimension, *n* of a few thousand for a fast GPy proof (powers of two for *m*, e.g. SoD up to a few thousand, FITC to a smaller *m* where memory forces it, matching CWM's asymmetry).
- **One real regression task:** SARCOS-like or a CIP-0004 UCI stand-in with a fixed seeded train/test split.
- Full CWM dataset sizes and their public dumps are a **scheduled** extension, not the acceptance bar for the GPy slice.

### Success criterion ("are they right about SoD?")

On the first-wave tasks, SoD or Hybrid Pareto-dominates FITC on **hyperparameter-learning time versus test NLPD/MSLL** for most of the *m*-grid. FITC may still win at a fixed **test-time** budget, as in CWM. If the claim fails on modern GPy, the CIP records that as a finding and feeds CIP-0004's pilot matrix design (SoD may still remain a mandatory baseline even if it loses).

### Slice 1 finding (2026-12-08)

First-wave artefacts: `results/bakeoff_sod_fitc.json` / `.csv` (162 rows; gitignored). Tasks `synth_d2`, `synth_d8`, `standin_d8`; *m* ∈ {16, 32, 64, 128, 256, 512}; seeds {0, 1, 2}.

| Lens | Result |
|------|--------|
| Equal *m* | FITC best median NLPD in **18/18** cells. Hybrid approaches FITC as *m* grows; pure SoD trails. |
| Time-matched | Best SoD/Hybrid with train time ≤ median FITC train time at that *m* wins NLPD on **13/18** cells. FITC edges or ties mainly at the largest FITC budgets (*m* = 512, and mid/high *m* on `standin_d8`). |
| Test s/point | Same order across methods at fixed *m*; not decisive on this *n*. |

**Verdict: yes on the CWM training-time claim, led by Hybrid rather than pure SoD.** Equal-*m* comparisons still favour FITC, exactly as CWM warned. For CIP-0004 A2, keep both baselines; use Hybrid as the primary training-time Pareto arm.

**Pause:** Slice 2 (runner `fit`, multi-framework) waits on the CIP-0004 training sub-CIP or an explicit deferral — do not start it from this finding alone.

### Delivery slices

**Slice 1 — GPy-only (first backlog after Accept).** A driver such as `scripts/bakeoff_sod_fitc.py` builds seeded arrays, sweeps *m*, fits SoD / FITC / Hybrid in GPy, writes a long-table of metrics versus times, and optionally dumps fitted wire YAML. Documented in `docs/benchmarks.md` as experimental / scheduled, not PR-gating. Does **not** extend `schemas/task.schema.json` with `fit`.

**Slice 2 — after the training sub-CIP.** Replace the GPy-local loop with runner `fit`, shared init/budget, and oracle re-evaluation of exported models. Expand to frameworks that declare `ftc` / `fitc` (GPc, GPmat, GPML; GPflow once a FITC adapter exists). Fold rows into the CIP-0004 pilot matrix and results store.

### Relation to CIP-0004 families

- **A2** gains SoD and Hybrid as mandatory baselines whenever FITC (or DTCVar) appears in a trained sparse comparison.
- **R** (reference rows) may also list SoD at selected *m* as a dumb baseline for exact-GP family A1 on large *n*.
- This CIP does not replace the training, tasks, or store sub-CIPs; it is the first empirical consumer of trained sparse evaluation and a design input for those sub-CIPs.

## Implementation Plan

1. Propose this CIP; update CIP-0004's family and sub-CIP tables to cite CIP-000F and SoD/Hybrid baselines.
2. Accept after design review; then create backlog tasks (GPy bake-off driver, docs, scheduled run notes).
3. Implement Slice 1 (GPy-only); interpret curves against the success criterion; pause before multi-framework work.
4. When the training sub-CIP lands, migrate Slice 1 onto `fit` and expand frameworks (Slice 2).
5. Close when Slice 2 results are in the pilot matrix (or explicitly defer Slice 2 with a linked backlog item) and compress findings into `docs/benchmarks.md`.

## Backward Compatibility

Additive. No change to goldens, wire 0.1 semantics, or CIP-0005 fixed-parameter benchmarks. Slice 1 adds a script and documentation outside the PR conformance gate. Slice 2 depends on additive runner `fit` from the training sub-CIP.

## Testing Strategy

- Slice 1: deterministic seeds reproduce ranks of methods on a tiny smoke task; metric formulas checked against a hand calculation on a toy problem; fitted wire dumps validate against `schemas/model.schema.json`.
- Slice 2: oracle audit of exported fitted models (CIP-0004 rule: evaluation faults separate from fit quality); capability-driven skips for frameworks without `fitc` / `fit`.
- Timing remains informational (never gates the build), consistent with CIP-0005.

## Related Requirements

None yet. Trained evaluation requirements, if written, should live under CIP-0004's umbrella and link upward to project tenets rather than downward to this CIP.

## Implementation Status

- [x] CIP drafted (Proposed)
- [x] CIP-0004 updated to cite SoD/Hybrid and CIP-000F
- [x] Accepted; Slice-1 backlog tasks created
- [x] Slice 1: GPy-only SoD / FITC / Hybrid bake-off driver (`2026-12-08_sod-fitc-bakeoff-driver`)
- [x] Slice 1: document experimental bake-off in `docs/benchmarks.md` (`2026-12-08_sod-fitc-bakeoff-docs`)
- [x] Interpret SoD claim on first-wave tasks (`2026-12-08_sod-claim-interpretation`) — Hybrid-led yes on train-time axis; pause before Slice 2
- [ ] Slice 2: migrate to training-protocol `fit` and multi-framework pilot rows (paused; needs training sub-CIP)

## References

- K. Chalupka, C. K. I. Williams, I. Murray, "A Framework for Evaluating Approximation Methods for Gaussian Process Regression", JMLR 14:333–350, 2013. https://jmlr.org/papers/v14/chalupka13a.html
- Project page and code: https://homepages.inf.ed.ac.uk/imurray2/pub/13gp_compare/
- J. Quiñonero-Candela, C. E. Rasmussen, "A unifying view of sparse approximate Gaussian process regression", JMLR 6:1939–1959, 2005.
- E. Snelson, Z. Ghahramani, "Sparse Gaussian processes using pseudo-inputs", NeurIPS 2006.
- gp-scuderia CIP-0004 (umbrella evaluation), CIP-0005 (fixed-parameter benchmarks, closed).
