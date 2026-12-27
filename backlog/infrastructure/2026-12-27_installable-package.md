---
id: "2026-12-27_installable-package"
title: "Installable gp-scuderia package"
status: "In Progress"
priority: "High"
created: "2026-12-27"
last_updated: "2026-12-27"
category: "infrastructure"
related_cips: ["0011", "000E"]
owner: "Neil Lawrence"
dependencies: ["2026-12-27_compare-gradients-and-gplvm"]
tags:
- backlog
- packaging
- releases
---

# Task: Installable gp-scuderia package

## Description

CIP-0011 steps 1, 2 and 6: shared path lookup, `pyproject.toml` with the data included, the
`gp-scuderia` command, and a CI job that tests the installed wheel. Tagging `v0.1.0` is
the owner's step.

## Acceptance Criteria

- [ ] `gp_scuderia.paths.root()` used by the package and the consumer commands
- [ ] Wheel builds with schemas, registry, examples, references, benchmarks, frameworks and ci
- [ ] `gp-scuderia compare`, `benchmarks`, `validate` and `pins` run outside a checkout
- [ ] `scripts/*.py` keep working from a checkout
- [ ] `make_references.py` refuses installed data
- [ ] CI job tests the installed wheel

## Related

- CIP: 0011, 000E

## Progress Updates

### 2026-12-27

Task created from CIP-0011.
