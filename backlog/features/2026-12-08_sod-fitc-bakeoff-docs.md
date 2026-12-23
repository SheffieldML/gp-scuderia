---
id: "2026-12-08_sod-fitc-bakeoff-docs"
title: "Document experimental SoD / FITC bake-off in benchmarks docs"
status: "Completed"
priority: "Medium"
created: "2026-12-08"
last_updated: "2026-12-08"
category: "features"
related_cips: ["000F"]
owner: "Neil Lawrence"
dependencies: ["2026-12-08_sod-fitc-bakeoff-driver"]
tags:
- backlog
- cip000F
- documentation
- benchmarks
---

# Task: Document experimental SoD / FITC bake-off in benchmarks docs

## Description

Add CIP-000F Slice 1 documentation to `docs/benchmarks.md`: how to run the GPy bake-off driver, what metrics and plots it produces, that it is experimental / scheduled (not PR-gating), and how it relates to the closed CIP-0005 fixed-parameter suite and the future CIP-0004 training protocol.

## Acceptance Criteria

- [x] `docs/benchmarks.md` describes the bake-off, CLI invocation, output artefacts, and non-gating policy.
- [x] Cross-links CIP-000F and notes that multi-framework `fit` migration is Slice 2.

## Related

- CIP: 000F
- Depends on: `2026-12-08_sod-fitc-bakeoff-driver`

## Progress Updates

### 2026-12-08
Created after CIP-000F was Accepted.

### 2026-12-08
Documented experimental bake-off in `docs/benchmarks.md`. Status → Completed.
