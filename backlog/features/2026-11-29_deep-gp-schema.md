---
id: "2026-11-29_deep-gp-schema"
title: "Deep GP schema, registry and negative fixtures"
status: "Completed"
priority: "High"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0008"]
owner: "Neil Lawrence"
dependencies: ["2026-11-29_vi-wire-format"]
tags:
- backlog
- cip0008
---

# Task: Deep GP schema, registry and negative fixtures

## Description

Add `models.deep_gp` to the model schema and to the reserved registry section, with negative fixtures for each rule (layer widths, inducing inputs per layer, missing `variational` block).

## Acceptance Criteria

- [x] Schema accepts a deep GP document that extends the `vi` block (flat document, per-layer `variational`; see CIP-0008 wire format)
- [x] Reserved registry entry for `models.deep_gp`
- [x] One negative fixture per rule, each rejected by `validate.py` (11 in `tests/invalid/`, 11 in `tests/invalid_crossfield/`, with the reason checked by hand)

## Related

- CIP: 0008 (gp-scuderia), step 2

## Progress Updates

### 2026-11-29
Created from the accepted CIP-0008.

### 2026-11-29 (completed)
- `models.deep_gp` added to `schemas/model.schema.json`: `layers`, `monte_carlo`, per-layer `deepLayerNode` and `deepVariationalNode`; the top-level `kernel` moves to the single-layer branch; the single-layer `vi` branch excludes deep GP.
- `scripts/validate.py` `deep_errors`: layer width chain, inducing and mean-map widths, `q_mean` and `q_chol` sizes, lower-triangular and positive-diagonal factors, `data.Y` width and rows, `input_dim` and `output_dim`.
- Reserved entry `models.deep_gp` in `registry/types.yaml`.
- Positive fixture `tests/valid/deep_gp_two_layer.yaml` (schema and cross-field only; no oracle).
- Deferred to later steps: non-whitened `q_u` without a conversion, which is an adapter concern and belongs with the GPc and GPyTorch/GPflux adapters.

