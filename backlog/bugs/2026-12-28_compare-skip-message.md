---
id: "2026-12-28_compare-skip-message"
title: "compare --against: say where a skipped golden's reference is"
status: "Completed"
priority: "Medium"
created: "2026-12-28"
last_updated: "2026-12-28"
category: "bugs"
related_cips: ["000E"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- conformance
- references
---

# Task: compare --against: say where a skipped golden's reference is

## Description

With `--against gpy@1.16.0`, ten goldens print `golden has no x-reference entry for profile
gpy@1.16.0`. This reads as though reference values are missing. They are stored under another
profile (`independent@linear_basis`, `independent@deep_frozen_eps` or `gpflow@2.11.2`), and are
used when `--against` is omitted. Nothing in the output says how many goldens were not compared.

## Acceptance Criteria

- [x] A skipped golden's message names the profiles that hold its reference
- [x] `compare` ends with the number of goldens compared, refused and not compared
- [x] When `--against` caused skips, the output says that omitting it uses each golden's default profile
- [x] Result statuses and exit codes are unchanged
- [x] `scripts/check_compare.py` covers the message and the counts

## Related

- CIP: 000E

## Progress Updates

### 2026-12-28

Task created and implemented.
