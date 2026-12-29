---
id: "2026-12-29_library-reference-records"
title: "mlai, GPflow and GPyTorch reference records"
status: "Proposed"
priority: "Low"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0012", "000E"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_reference-agreement-check"]
tags:
- backlog
- references
---

# Task: mlai, GPflow and GPyTorch reference records

## Description

Add records from other libraries where they support the golden, as a further check on GPy and on the independent
calculations. Optional: no other CIP-0012 task waits for it. CIP-0012, section 3 and step 6.

## Acceptance Criteria

- [ ] `scripts/make_references.py` generates through the adapter of the profile's framework, and imports only that adapter
- [ ] `mlai` and GPyTorch have profiles with pinned install files, and GPflow uses its existing one
- [ ] Records are added for the goldens listed in the notes, each with its jitter and a tolerance set under CIP-000B
- [ ] The agreement check passes, or a disagreement is recorded with an upstream link
- [ ] `references/default.yaml` ranks them after the independent profiles
- [ ] GPy records regenerate unchanged

## Implementation Notes

- Goldens that matched on 2026-12-28:

  | Library | Goldens |
  |---|---|
  | `mlai` | `dtcvar_ard_data`, `dtcvar_mean_constant`, `ftc_prod_matern52`, `ftc_standardize` |
  | GPflow | the same four, and `ftc_rbf_white` |
  | GPyTorch | `deep_one_layer` |

- The version guard in `make_references.py` maps only GPy and GPflow to package names.
- If this lands before ranked selection, leave `default.yaml` alone and add the ranking there.

## Related

- CIP: 0012, 000E
- Backlog: 2026-12-29_reference-agreement-check

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
