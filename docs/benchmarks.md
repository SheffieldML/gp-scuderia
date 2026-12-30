# Benchmark suite

The benchmark suite (`benchmarks/*.yaml`, driven by `scripts/benchmarks.py`) measures accuracy, numerical stability, gradient agreement, sparse-approximation invariants, GP-LVM quantities, and evaluation timing at fixed wire parameters (CIP-0005). An experimental **trained** bake-off (CIP-000F) sits beside that suite; it is not part of the PR gate.

## Benchmark catalogue

| File | Measures | Tier(s) |
|------|----------|---------|
| `conditioning.yaml` | Log likelihood and predictions as noise decreases (`1e-1` down to `1e-4`) and on duplicated inputs | `pr`, `scheduled` |
| `lengthscale_extremes.yaml` | Very short and very long lengthscales | `pr`, `scheduled` |
| `size_accuracy.yaml` | Accuracy scaling across dataset sizes and high-dimensional ARD | `pr`, `scheduled` |
| `gradient_agreement.yaml` | Exact `d log L / d theta` on wire parameters (requires `operations: [gradient]`) | `pr`, `scheduled` |
| `sparse_properties.yaml` | Variational bound ordering (`DTCVar <= FTC`), collapse as `Z -> X`, and FITC/DTCVar checks | `pr`, `scheduled` |
| `timing_exact.yaml` | Cold and warm evaluation time for exact GP regression | `pr`, `scheduled` |
| `timing_coregionalized.yaml` | Cold and warm evaluation time for exact GPs with a coregionalized kernel | `pr`, `scheduled` |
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

## Comparing the speed of two versions

`pair` times one Python framework in two environments, alternating between them so that drift of the machine affects both alike. Both need the same `gp-scuderia`. Compare an environment with itself first: every difference from 1 is noise, and a limit below that noise is of no use.

```bash
# noise check: the same environment on both sides
gp-scuderia pair gpy --base base/bin/python --subject base/bin/python --data bench-data --json noise.json

# the comparison; exits 1 if a case is more than 1.25 times slower, 3 if that is inconclusive
gp-scuderia pair gpy --base base/bin/python --subject subject/bin/python --data bench-data \
    --fail-over 1.25 --fail-over 'timing_coregionalized__*=3' --json pair.json
```

The second `--fail-over` is an exception for the cases that match. Without the option, speed does not affect the exit code. See CIP-0011, Section 3.

## Task descriptors, oracle jitter, and known deviations

- **Task descriptors:** every generated benchmark case records problem descriptors (dataset size, dimension, condition number, noise ratio) verified by `scripts/check_descriptors.py`.
- **Reference-profile jitter conventions:** GPy 1.13.2 adds a hard-coded `1e-8` jitter to the noise variance in exact inference and adds `1e-8` (VarDTC) or `1e-6` (FITC) to the diagonal of `Kuu` in sparse approximations. The `gpy@1.16.0` profile adds no jitter in exact inference and `1e-6` to `Kuu` in both; GPy 1.16.0's own VarDTC default is still `1e-8`, and the adapter sets `1e-6`. Goldens record those values under `x-reference.gpy@1.13.2.oracle.jitter` (and optional `oracle.features`), allowing newer GPy releases to reproduce older goldens and letting benchmarks gate `known` deviations only when the reference profile lacks explicit jitter control. See CIP-000E and `references/`.
- **Known deviations:** `known` in a benchmark file maps framework and case to a reason. Only a mismatch between finite numbers can be known: a refusal or an error still fails, and so does a NaN or infinite result, for cases and property checks alike and whether or not the entry is `intermittent:`. A deviation also counts as infinite when shapes or parameter names differ. A number the runner writes as JSON `null` or `"NaN"` is read as NaN. A case that was not run, or was refused or failed, has no value at all: the property checks leave it out, and are `skipped` if too few cases remain. `{why, fixed_by: feature}` applies only while the oracle lacks the feature, and `{why, introduced_by: feature}` only once it has it. A reason starting with `intermittent:` marks a difference that depends on rounding, so a match is accepted as well. The size of a finite known difference is not checked, so a new error there is only caught by the goldens and the other cases.
- **Timing protocol:** runners report both `seconds_cold` (first evaluation, including JIT/precompilation for GPJax and Julia) and warm median times over repeated evaluations, measured under `threads=1` and `threads=all`. A benchmark that lists `gradient` under `operations` also times the gradient, as a task of its own, and the result holds each under `timing_by_operation`.
- **Tolerances:** numerical agreement tolerances follow the four-category framework in CIP-000B (Category A: exact analytic `1e-10`/`1e-8`; Category B: variational/ELBO `1e-8`/`1e-6`; Category C: iterative/Laplace `1e-6`/`1e-4`; Category D: posterior moments for INLA/MCMC).

## Experimental: CWM-style SoD / FITC / Hybrid bake-off (CIP-000F)

CIP-0005 answers questions at **fixed** wire parameters. It cannot test whether Subset of Data (SoD) still beats FITC on a **hyperparameter-learning time** budget — the Chalupka, Williams and Murray (JMLR 2013) claim. [CIP-000F](../cip/cip000F.md) adds a GPy-only trained bake-off as Slice 1 of that work. Outputs under `results/` are gitignored; timing and scores are **informational and must not gate CI** (same policy as suite timing).

Relation to the rest of the programme:

- **CIP-0005 / this suite:** fixed-parameter conformance and scaling; unchanged.
- **CIP-000F Slice 1:** GPy-local fit loop in `scripts/bakeoff_sod_fitc.py` (no runner `fit` yet).
- **CIP-0004 training sub-CIP / Slice 2:** migrate the bake-off onto a multi-framework `fit` contract and fold SoD/Hybrid into the A2 pilot matrix.

### Methods and metrics

| Method | What it does |
|--------|----------------|
| `sod` | Exact GP on an *m*-point random training subset; type-II ML; predict with that model |
| `fitc` | FITC on all *n* points with the same *m* inducing locations; type-II ML; FITC predict |
| `hybrid` | Optimise under SoD; copy kernel/noise into FITC with the same *Z*; one FITC precompute; no further hyper search |

Scores: **SMSE** and **MSLL** (paper fidelity), **NLPD** and **RMSE** (CIP-0004). Costs: **hyperparameter-learning seconds** and **test seconds per point** (predictive variances included).

### How to run

Use the GPy environment (`.venv-gpy`). Smoke mode is for a quick deterministic check; the default grid is the first-wave size (*n* ≈ 2k, larger *m*).

```bash
# Smoke (tiny n, m in {8,16,32}, one seed)
.venv-gpy/bin/python scripts/bakeoff_sod_fitc.py --smoke \
  --out results/bakeoff_smoke.json \
  --dump-wire results/bakeoff_smoke_wire

# First-wave grid (optional wire dumps)
.venv-gpy/bin/python scripts/bakeoff_sod_fitc.py \
  --out results/bakeoff_sod_fitc.json \
  --dump-wire results/bakeoff_wire
```

Useful flags: `--methods sod fitc hybrid`, `--seeds 0 1 2`, `--max-iters N`.

### Output artefacts

- `*.json` — long table under `rows` (`schema: cip000F.bakeoff.v1`), one row per (task, method, *m*, seed).
- `*.csv` — same rows for plotting error-versus-time curves.
- Optional `--dump-wire` YAML — fitted models via `gpy_adapter.to_wire` for later oracle audit.

### Slice 1 finding (informational)

On the first-wave grid (162 rows under `results/bakeoff_sod_fitc.*`), **equal-*m* FITC always wins median NLPD**, while **Hybrid (and sometimes larger-*m* SoD) wins most time-matched comparisons** against FITC's wall clock — the CWM training-time claim holds on modern GPy, led by Hybrid. FITC still edges the largest budgets. See CIP-000F for the full table and the pause before Slice 2.

Plot **NLPD or MSLL against hyperparameter-learning time** (and separately against test time per point) from the CSV when revisiting the curves.
