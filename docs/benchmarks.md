# Benchmark suite

The benchmark suite (`benchmarks/*.yaml`, driven by `scripts/benchmarks.py`) measures accuracy, numerical stability, gradient agreement, sparse-approximation invariants, GP-LVM quantities, and evaluation timing at fixed wire parameters — before training/optimisation protocols are introduced.

## Benchmark catalogue

| File | Measures | Tier(s) |
|------|----------|---------|
| `conditioning.yaml` | Log likelihood and predictions as noise decreases (`1e-1` down to `1e-4`) and on duplicated inputs | `pr`, `scheduled` |
| `lengthscale_extremes.yaml` | Very short and very long lengthscales | `pr`, `scheduled` |
| `size_accuracy.yaml` | Accuracy scaling across dataset sizes and high-dimensional ARD | `pr`, `scheduled` |
| `gradient_agreement.yaml` | Exact `d log L / d theta` on wire parameters (requires `operations: [gradient]`) | `pr`, `scheduled` |
| `sparse_properties.yaml` | Variational bound ordering (`DTCVar <= FTC`), collapse as `Z -> X`, and FITC/DTCVar checks | `pr`, `scheduled` |
| `timing_exact.yaml` | Cold and warm evaluation time for exact GP regression | `pr`, `scheduled` |
| `timing_laplace.yaml` | Cold and warm evaluation time for Laplace classification | `pr`, `scheduled` |
| `timing_sparse.yaml` | Cold and warm evaluation time for sparse GPs | `pr`, `scheduled` |
| `gplvm_bound_agreement.yaml` | Bayesian GP-LVM variational bound agreement (requires `operations: [bound]`) | `pr`, `scheduled` |
| `gplvm_collapse_to_sparse.yaml` | Bayesian GP-LVM collapsing to `dtcvar` as latent variance vanishes | `pr`, `scheduled` |
| `gplvm_gradient_agreement.yaml` | GP-LVM gradients with respect to kernel and latent parameters | `pr`, `scheduled` |
| `psi_statistics.yaml` | Analytic `psi0`, `psi1`, `psi2` kernel expectations (requires `operations: [psi]`) | `pr`, `scheduled` |
| `gplvm_timing.yaml` | Evaluation timing for GP-LVM operations | `pr`, `scheduled` |

Deep GP benchmarks and goldens (`examples/deep/`, `models.deep_gp`) belong exclusively to the `deep` tier and require `models: [deep_gp]` in `frameworks/<name>.yaml`.

## Tiers and CI workflows

- **`pr` tier** (`.github/workflows/conformance.yml`): runs on every push and pull request. Generates small benchmark cases with the pinned GPy oracle, runs accuracy/gradient/sparse checks as gating tests, and runs timing as informational (`continue-on-error: true`, because hosted runners are noisy).
- **`scheduled` tier** (`.github/workflows/benchmarks-scheduled.yml`): runs weekly on larger cases and against both `pinned` and `latest` package releases.
- **`deep` tier** (`.github/workflows/deep.yml`): runs weekly (and via `workflow_dispatch`) only for frameworks declaring `models: [deep_gp]` (currently `gpc`, `gpytorch`, `gpflux`). Never runs on pull requests.

## Running locally

```bash
# 1. Generate benchmark datasets using the GPy oracle environment
python scripts/benchmarks.py generate --out bench-data

# 2. Run accuracy, gradient, and property checks for a framework
python scripts/benchmarks.py run gpflow --data bench-data --mode pinned --json results/bench-gpflow.json

# 3. Run timing (single-thread and all-thread)
python scripts/benchmarks.py time gpflow --data bench-data --tier pr --threads 1
python scripts/benchmarks.py time gpflow --data bench-data --tier pr --threads all

# Filter by tier (pr, scheduled, deep)
python scripts/benchmarks.py generate --out deep-data --tier deep
```

## Task descriptors, oracle jitter, and known deviations

- **Task descriptors:** every generated benchmark case records problem descriptors (dataset size, dimension, condition number, noise ratio) verified by `scripts/check_descriptors.py`.
- **Reference-profile jitter conventions:** GPy 1.13.2 adds a hard-coded `1e-8` jitter to the noise variance in exact inference and adds `1e-8` (VarDTC) or `1e-6` (FITC) to the diagonal of `Kuu` in sparse approximations. The `gpy@1.16.0` profile adds no jitter in exact inference and `1e-6` to `Kuu` in both; GPy 1.16.0's own VarDTC default is still `1e-8`, and the adapter sets `1e-6`. Goldens record those values under `x-reference.gpy@1.13.2.oracle.jitter` (and optional `oracle.features`), allowing newer GPy releases to reproduce older goldens and letting benchmarks gate `known` deviations only when the reference profile lacks explicit jitter control. See CIP-000E and `references/`.
- **Known deviations:** `known` in a benchmark file maps framework and case to a reason. Only a mismatch can be known: a refusal or an error still fails. `{why, fixed_by: feature}` applies only while the oracle lacks the feature, and `{why, introduced_by: feature}` only once it has it. A reason starting with `intermittent:` marks a difference that depends on rounding, so a match is accepted as well. A known case is not checked for size, so a new error there is only caught by the goldens and the other cases.
- **Timing protocol:** runners report both `seconds_cold` (first evaluation, including JIT/precompilation for GPJax and Julia) and warm median times over repeated evaluations, measured under `threads=1` and `threads=all`.
- **Tolerances:** numerical agreement tolerances follow the four-category framework in CIP-000B (Category A: exact analytic `1e-10`/`1e-8`; Category B: variational/ELBO `1e-8`/`1e-6`; Category C: iterative/Laplace `1e-6`/`1e-4`; Category D: posterior moments for INLA/MCMC).
