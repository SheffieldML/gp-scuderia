# Changelog

A release fixes the numbers a framework is compared with, because the goldens, reference profiles and tolerances ship in the package. Each entry lists added or changed goldens, changes of profile status, and changes of tolerance. A patch release changes none of these (CIP-0011).

## Unreleased

No change to goldens, reference profiles or tolerances.

- `compare --against` with a profile that is not declared is an error, and lists the declared ones. It used to skip every golden and exit 0.
- `compare` exits 1 when it compares no golden, whether they were skipped or refused. A run that exited 0 in this way now fails.
- `pair` compares the speed of a framework in two environments. It alternates between them, reports the ratio with an interval, and checks that both compute the same numbers. `--fail-over` makes it a gate.
- `benchmarks time` also times the gradient in `timing_exact`, `timing_sparse` and `gplvm_timing`, for frameworks that declare it. Results gain `timing_by_operation` and the BLAS of the runner's own process.
- `gplvm_timing` has a `pr` tier, and `timing_coregionalized` is new.
- The GPy adapter computes a Bayesian GP-LVM once when it builds the model. It used to do so two or three times, depending on the GPy version, which made GPy 1.20 look slower than 1.16. Values are unchanged. `gplvm_timing` results for GPy are faster, so do not compare them with earlier ones.

## 0.1.0 (2026-12-29)

First release. The wire format is at `schema_version` `0.1`.

### Package

- Installs the `gp-scuderia` command, with `compare`, `benchmarks`, `validate` and `pins`. Frameworks are never dependencies.
- Covers frameworks with a Python runner: GPy, GPc, GPflow, GPflux, GPJax, GPyTorch and mlai. The Octave, R and Julia runners need a checkout, as does regenerating references.
- `compare` checks log likelihoods and predictions, and gradients, the Bayesian GP-LVM bound and psi statistics where the framework declares them.

### Reference profiles

| Profile | Status | Goldens |
|---|---|---|
| `gpy@1.16.0` (default) | active | 12 |
| `gpy@1.13.2` | previous | 11 |
| `gpflow@2.11.2` | active | 2 |
| `independent@linear_basis` | active | 7 |
| `independent@quadrature` | active | 1 |
| `independent@deep_frozen_eps` | active | 1 |

There are 23 goldens with stored references. Some have more than one.

### For users of an earlier commit

- The `gpy@1.16.0` numbers were regenerated with that profile's own jitters. They had been made with the 1.13.2 ones. The changes are all within the tolerances.
- Sparse benchmarks are generated as `models.sparse_gp_regression`, not `models.gp_regression`.
- A NaN or infinite result always fails, including in a benchmark listed under `known`.

### Known limits

- The size of a finite `known` difference is not checked.
- Timing measures one installation at a time. Paired timing of two versions and gradient timing are not included yet (CIP-0011 steps 4 and 5).
