---
id: "2026-12-29_framework-supplied-results"
title: "Report which parts of a result the framework supplied"
status: "Proposed"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0012", "0009"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- conformance
- references
---

# Task: Report which parts of a result the framework supplied

## Description

For five linear-basis goldens the GPy adapter gives GPy's kernel and noise to this repository's own algebra, and
`compare gpy` reports a full match. Results should say what the framework supplied.
CIP-0012, section 5 and step 4.

## Acceptance Criteria

- [ ] `schemas/result.schema.json` has an optional `framework_supplied` list, and existing results stay valid
- [ ] The GPy adapter sets it to kernel and noise where it calls `linear_basis.reference`, and nowhere else
- [ ] `compare gpy` marks exactly the five goldens as `kernel, noise only`, and counts them in the summary
- [ ] The label is in the JSON output, and the CI report shows it
- [ ] Statuses and exit codes do not change
- [ ] `docs/adding-a-framework.md` tells adapter authors when to set it

## Implementation Notes

- The adapter sets the field in `_linear_basis_reference`, beside the shared call, so that it cannot drift from what ran.
- `make_references.py` and similar scripts copy the adapter's output into goldens. Drop the field there, as `provider` is now.
- CIP-0012 leaves open whether to cover arithmetic that adapters do in their own code (Laplace moments of `y`, and the deep GP
  bound). Settle that with Neil before widening the field; this task does not need it.
- Independent of the other CIP-0012 tasks.

## Related

- CIP: 0012, 0009
- Documentation: `scripts/report.py`, `docs/adding-a-framework.md`

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
