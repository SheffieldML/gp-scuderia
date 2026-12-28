---
id: "2026-12-29_known-max-deviation"
title: "Limit the size of known benchmark deviations"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0005", "000B"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- benchmarks
- conformance
---

# Task: Limit the size of known benchmark deviations

## Description

A `known` entry in `benchmarks/*.yaml` excuses any finite mismatch, however large. A new error in a listed
case is therefore reported as `ok known`, and is caught only by the goldens and the cases that are not
listed. `scripts/check_sparse_properties.py` currently asserts that a log likelihood deviation of 1e6 passes.

There are 66 entries across 11 frameworks, 16 of them for GPc, where they cover most of the sparse cases.

This takes up the proposal at the end of `2026-12-28_known-excuses-nan`, which has the measurements behind it.
An entry gains a limit for each quantity:

```yaml
dtcvar_16: {why: "Kuu jitter ...", max_deviation: {log_likelihood: 0.1, mean: 1.0e-6, var: 3.0e-5}}
```

## Acceptance Criteria

- [ ] A known case whose deviation exceeds its `max_deviation` fails, and the message gives the quantity, the deviation and the limit
- [ ] When an entry has `max_deviation`, a quantity it does not list keeps its ordinary tolerance
- [ ] A known property check takes one number, the largest violation allowed
- [ ] `max_deviation` works with `intermittent:`, `fixed_by` and `introduced_by`
- [ ] An entry can hold a different limit for each reference profile, since the size depends on the reference's jitter
- [ ] A misspelt quantity in `max_deviation` is an error
- [ ] A check lists the entries that have no limit
- [ ] Every entry has a measured limit, with the measurement in `why`; the field is then required
- [ ] `docs/benchmarks.md` describes the field, and no longer says the size is unchecked
- [ ] No tolerance changes

## Implementation Notes

- Limits are in the units of the quantity, not multiples of the tolerance, so a change of tolerance does not
  move them. Gradient deviations are already relative to tolerance, so theirs are in that unit.
- Set each limit at 2 to 3 times the measured difference. It records what was explained, so it is not raised
  to make a run pass without a new explanation.
- One limit for all entries would not work: GPflow's known deviations from GPy 1.13.2 range from 1.1 to
  20,000 times tolerance.
- `known_reasons` returns only the reason and `apply_known` receives only that, so both need the limit.
- Start with the field optional, then measure one framework at a time. GPc first, as it has the most entries.
- Some frameworks run only in CI. Where `Kuu` is singular to rounding (M = 256) the size may vary between
  machines, so measure those on the CI platforms.

## Related

- CIP: 0005, 000B
- Backlog: 2026-12-28_known-excuses-nan, 2026-12-28_gpc-sparse-and-latent-benchmarks
- Documentation: `docs/benchmarks.md`

## Progress Updates

### 2026-12-29

Task created.
