---
id: "2026-12-28_known-excuses-nan"
title: "A known entry excuses a NaN result"
status: "Completed"
priority: "High"
created: "2026-12-28"
last_updated: "2026-12-28"
category: "bugs"
related_cips: ["0005", "0011"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- benchmarks
- conformance
---

# Task: A known entry excuses a NaN result

## Description

`apply_known` in `python/gp_scuderia/cli/benchmarks.py` turns any mismatch on a benchmark's `known`
list into `ok`, whatever its size. The property checks in `run` do the same. A NaN result is a
mismatch, so a framework that returns NaN for a listed case passes.

Found from GPc's CI, which compares GPyc with GPy 1.16.0. With NaN planted in GPc's sparse log
likelihood, `sparse_properties__dtcvar_16`, `size_accuracy__dtcvar_1000` and ten others were reported
as `ok known max dev/tol = nan`. Cases that are not listed failed correctly.

A `known` entry records an explained numerical difference between two conventions. NaN and infinity are
never that, so no entry should cover them.

## Acceptance Criteria

- [x] A NaN or infinite result fails a listed case, `intermittent:` or not, and the reason says why
- [x] The same holds for the property checks, including a NaN that is not the first violation
- [x] A value the runner writes as JSON null is treated as NaN; a case that was not run is still skipped
- [x] Finite known differences still pass, and no tolerance changes
- [x] Tests fail before the fix, including one that goes through `run`

## Related

- CIP: 0005, 0011
- Backlog: 2026-12-28_nan-passes-comparisons, 2026-12-28_gpc-sparse-and-latent-benchmarks

## Progress Updates

### 2026-12-28

Task created.

The rule is now in one place: `apply_known` settles both cases and property checks, and leaves a mismatch
that involves a non-finite number as a failure.

**Missing values.** Three things looked alike and are not:

| Runner output | Before | Now |
|---|---|---|
| NaN or infinity | mismatch, excused by `known` | mismatch, always fails |
| JSON null or the string "NaN", as some JSON writers in other languages give for NaN | `run` stopped with a `TypeError`, and wrote no report | read as NaN |
| No result (outside the framework's capabilities, refused or failed) | left out of the property checks | unchanged; a refusal or an error still fails as a case |

An infinite deviation also stands for a wrong shape or different gradient names, so `known` no longer
excuses those either. No existing entry relies on it.

## Should a known entry carry a maximum deviation?

Not implemented. This is a proposal for a separate change.

**The gap.** A finite error inside a known case is still invisible, however large. For GPc against GPy
1.16.0 that covers most of the sparse cases, so an error in GPc's DTCVar could pass all of
them, and be caught only by the sparse goldens, the lower bound check and the unlisted M = 512 case.

**One limit for all entries would not work.** The largest deviations of GPflow from GPy 1.13.2, all from
the two jitter conventions, are:

| Case | Log likelihood | Deviation / tolerance |
|---|---|---|
| `gradient_agreement__dtcvar_16` | (gradient) | 1.1 |
| `sparse_properties__dtcvar_512` | 0.0028 | 28 |
| `size_accuracy__dtcvar_1000` | 0.0045 | 45 |
| `sparse_properties__dtcvar_16` | 0.056 | 560 |
| `conditioning__noise_1e-4` | 0.37 | 3,700 |
| `sparse_properties__dtcvar_64` | 2.0 | 20,000 |

A limit that passes the last would allow the first to grow by four orders of magnitude.

**Recommendation: yes, per entry and per quantity**, for example

    dtcvar_16: {why: "Kuu jitter ...", max_deviation: {log_likelihood: 0.1, mean: 1.0e-6, var: 3.0e-5}}

- In the units of the quantity, not multiples of the tolerance, so a change of tolerance does not move it.
  Gradients already have a deviation relative to tolerance, so theirs would be in that unit.
- Per quantity, because above the log likelihood is far outside its tolerance while the mean is often
  inside. A quantity that is not listed keeps its ordinary tolerance. That alone would catch an
  error in the mean of a case known only for its log likelihood.
- Set from a measured difference with a margin of about 2 to 3, and the measurement stated in `why`. The
  limit records what was explained, so it must not be raised to make a run pass without a new explanation.
- For a property check, one number: the largest violation allowed.

**Points to settle first.**

- The size depends on the reference. GPc has entries that apply to both GPy 1.13.2 (jitter 1e-8) and 1.16.0
  (1e-6), which need a limit for each, or two entries using `fixed_by` and `introduced_by`. An
  entry holds one condition per case today, so this needs a list or a mapping by profile.
- Where Kuu is singular to rounding (M = 256) the size may vary between machines. Measure on
  the CI platforms before setting those.
- There are 66 entries for 11 frameworks, some of which only run in CI. The field could start as optional,
  with a check that lists entries without it, and become required once each has been measured.

## Verification

- The new tests failed before the fix. All the check scripts in the conformance workflow's first job pass.
- `benchmarks run` (pr tier, GPy 1.13.2 references) passes for GPy, GPflow, GPyTorch and GPJax, and the
  output for the last three is the same as before the fix, known differences included.
- With NaN planted in GPflow's DTCVar log likelihood, `benchmarks run gpflow` fails on every sparse case
  and on both property checks.
- GPc was not installed, so its `known` list was run against GPy 1.16.0 references with a stand-in that
  returns the reference, offset by 0.01 in the listed cases. That passes. With NaN in the sparse log
  likelihoods, the old code reports 12 cases as `ok known`, as in GPc's CI, and the new code fails all of them.
- The R, Julia and Octave frameworks and the installed wheel were not run.
