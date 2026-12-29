---
id: "2026-12-29_ranked-reference-selection"
title: "Ranked references that exclude the framework under test"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0012", "000E", "0011"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_independent-dense-exact", "2026-12-29_independent-dense-sparse", "2026-12-29_independent-laplace", "2026-12-29_independent-gplvm"]
tags:
- backlog
- references
- conformance
---

# Task: Ranked references that exclude the framework under test

## Description

Let a rule in `references/default.yaml` give `profiles`, a ranked list. With no `--against`, `compare` then uses the first
profile that did not come from the framework under test. It never falls back to that framework's own numbers.
CIP-0012, sections 1 and 2 and step 3.

## Acceptance Criteria

- [ ] A rule may give `profile` or `profiles`, not both, and the schema enforces it
- [ ] With no `--against`, the subject's own profile is never selected, including an older version (`gpy@1.13.2` for GPy)
- [ ] A golden with only the subject's records is reported as `not compared: only reference is gpy's own`, and counted in the summary
- [ ] Every framework with no profile of its own resolves to the same profile as before, for every golden
- [ ] A listed profile that the golden does not hold is passed over; if none can be used, the result is reported and not treated as a match
- [ ] `compare gpy` still checks a gradient on every golden where it did before, or the change is listed in the PR
- [ ] `--against <declared profile>` behaves as before
- [ ] `scripts/check_compare.py` covers these, and `README.md`, `docs/overview.md` and `docs/adding-a-framework.md` describe them

## Implementation Notes

- This comes after the independent records, so that GPy does not lose comparisons in between.
- `resolve_profile` is called without a subject by other scripts, and must keep returning the first entry for them.
- `scripts/check_reference_profiles.py` has its own copy of the rule lookup, and reads `rule["profile"]` directly.
  `scripts/migrate_x_reference.py` also reads the defaults.
- The two `examples/vi/` goldens have only GPflow records, so GPflow will not be compared on them.
- `check_compare.py` always passes `--against`, so its stand-in runner needs a mode without it.

## Related

- CIP: 0012, 000E, 0011
- Backlog: 2026-12-29_independent-dense-exact, 2026-12-29_independent-dense-sparse, 2026-12-29_independent-laplace, 2026-12-29_independent-gplvm

## Progress Updates

### 2026-12-29

Task created from the CIP-0012 implementation plan.
