# Interchange overview (0.1)

## Encodings

- **YAML** — primary authoring format for golden fixtures. GPc reads YAML directly when built with `make YAML=1` (needs `yaml-cpp` built with the same compiler as GPc; Homebrew's clang build does not link against `g++`). The default GPc build reads JSON and refuses `.yaml` with a hint to convert (`gp_scuderia.io.to_json_twin`). Rebuild `CJson.o` when changing the flag.
- **JSON** — isomorphic machine encoding of the same tree. Octave, R, Julia, and default GPc runners consume `.json` twins.

## Units and parameter conventions

Parameters on the wire use **GPy-natural**, positive, untransformed values: `variance` is a variance, `lengthscale` is a length scale, and a Gaussian likelihood `variance` is a noise variance. Adapters convert at the boundary and refuse unsupported features rather than substituting silently.

| Framework | Native convention | Conversion |
|-----------|-------------------|------------|
| GPc | `inverseWidth`, noise precision `beta` | `1 / lengthscale^2`; `beta = 1 / variance` |
| GPmat | `inverseWidth`, noise precision `beta`, target `bias`/`scale` | `1 / lengthscale^2`; `beta = 1 / variance`; Jacobian added by adapter |
| GPML | `log(lengthscale)`, `log(sqrt(variance))`, `log(sqrt(noise))` | `log` / `sqrt` at boundary; `likErf` maps `y in {0,1}` to `{-1,+1}` |
| GPyTorch | `RBFKernel` has no variance; no white kernel | Wrap in `ScaleKernel` (`variance` ↔ `outputscale`); refuse `kern.white` |
| GPflow | Softplus-transformed constrained variables | Store constrained value; wire is constrained |
| GPflux | Stacked `GPLayer`s over GPflow kernels and `InducingVariables` | See deep GP section below |
| GPJax | Gaussian likelihood uses `obs_stddev` | `sqrt` / square |
| mlai | Natural variance/lengthscale; exact Gaussian and `dtcvar` | Direct mapping; refuses `kern.white`, `fitc`, non-Gaussian |
| kergp / DiceKriging / GauPro | R kernel parameterisations and nugget/variance conventions | See [docs/r-frameworks.md](r-frameworks.md) |
| AbstractGPs / GaussianProcesses.jl | `with_lengthscale` / log-parameterised `SE`, `Mat32`, `Mat52` | See [docs/julia-frameworks.md](julia-frameworks.md) |

## Semantics fixed by the format

- **Noise.** The Gram matrix is `K` (from `kernel`, including any `kern.white`) plus `likelihood.variance` on the diagonal. Both add.
- **Mean and target scaling.** With neither field the model is zero-mean and unscaled. Two optional fields change that, and are mutually exclusive in 0.1 because the order in which a mean function and a normalizer apply is not specified:
  - `mean: {type: mean.constant, value: c}` — prior mean `c` on the original target scale. Equivalent to fitting a zero-mean GP to `y - c`; no Jacobian term.
  - `mean: {type: mean.linear_basis, basis: {type: basis.polynomial, powers: [[0], [1]]}, beta: {mode: profiled}}` — prior mean `F(x) beta` with one basis column per multi-index (here `1` and `x`). `beta.mode` is part of the meaning because the modes report different log likelihoods: `fixed` (needs `value`), `profiled` (generalised least squares estimate), `flat_prior` (restricted likelihood, subtracting `0.5 log|F' K_y^-1 F|`), and `gaussian_prior` (needs `prior_mean`, `prior_cov`). `profiled` and `flat_prior` predict identically; predictive variance includes the universal-kriging term. Exact GP only in 0.1. See CIP-0009.
  - `normalizer: {type: normalizer.center, mean: m}` or `{type: normalizer.standardize, mean: m, std: s}` — the model was fitted to `(y - m) / s`. `likelihood.variance` and kernel parameters live on that normalized scale. Log likelihood and predictions are reported on the original scale, so the log likelihood includes the Jacobian `-n log s` (with `n` the number of target values) and predictive variance is multiplied by `s^2`.
  - Adapters that cannot realise a field raise. GPc and GPmat store `m = (y - bias) / scale`, so both fields map onto `bias` and `scale`. Neither toolbox's own objective includes the `-n log s` term, so the adapters add it when reporting.
- **Numerical references and tolerances.** Goldens carry `x-query` (shared evaluation inputs such as `Xnew` and `frozen_eps`) and structured `x-reference.<profile>` records keyed by named reference profiles under `references/` (CIP-000E). Library profiles (`gpy@1.13.2`, `gpflow@2.11.2`, …) and independent methods (`independent@linear_basis`, `independent@quadrature`, …) coexist; `compare.py --against <profile>` selects which record a run checks, and `references/default.yaml` supplies the default when `--against` is omitted. Provenance (framework/version/jitter convention or independent method) lives under each record's `oracle` object. Tolerance categories (exact analytic, variational/ELBO, Laplace/iterative, and posterior moments) are specified in CIP-000B.

## Non-Gaussian likelihoods and Laplace inference

`likelihoods.bernoulli` (probit link) and `likelihoods.poisson` (log link) require `inference: laplace` (or `vi` for Bernoulli) and prohibit `mean` and `normalizer` in 0.1. For Laplace inference, `approximation` is `ftc` and reference outputs include `log_likelihood`, observation-space `mean` and `var`, plus `latent_mean` and `latent_var`. Goldens: `laplace_bernoulli`, `laplace_poisson`.

## Variational inference

Single-layer variational inference (`inference: vi`, CIP-0001) carries a top-level `variational` block with `q_mean` (length `n`) and lower-triangular `q_chol` (`n x n`, positive diagonal), where `n` is the number of inducing points (`dtcvar`) or training points (`ftc`). Documents are single-output without `mean` or `normalizer`. The scalar objective reported is `elbo` rather than `log_likelihood`. Goldens: `examples/vi/vi_bernoulli`, `examples/vi/vi_gaussian_z_equals_x`.

## Hyperparameter integration (nested Laplace / INLA)

Models with `integrate: {method: nested_laplace, target: [...]}` (CIP-0007) integrate over the listed scalar kernel/likelihood parameters instead of holding them fixed. Requires `inference: laplace`, and each target path (e.g. `kernel.variance`) must have a `prior.log_gaussian` (`mu`, `sigma > 0`) in its node's `priors` map. Stated parameter values serve only as starting points; comparison checks posterior moments within tolerances. Example: `examples/inla/laplace_bernoulli_inla.yaml`.

## Stacked multi-output models (ICM and LCM)

Several outputs share one dataset, as in GPy's `GPCoregionalizedRegression`. `data.X` carries the output index as an integer column (column `q`, after the `q` input columns), `data.Y` has one column, and `output_dim` stays 1.

- `active_dims` on any kernel leaf lists the `X` columns it reads. A leaf without it reads every column; `lengthscale` lists must match the number of columns read.
- `kern.coregionalize` has `output_dim`, `W` (`output_dim x rank`), `kappa` (`output_dim` positive entries), and one active column holding the index. Its covariance is `B[i, j]` with `B = W W' + diag(kappa)`.
- ICM is `kern.prod` of a spatial kernel and a `kern.coregionalize`. LCM is `kern.add` of ICM terms.
- `likelihoods.mixed_gaussian` gives one noise variance per output and names the index column with `output_index_column`. The Gram is `K` plus `diag(variance[index])`.

GPy and GPc implement these in 0.1; other adapters refuse `active_dims` and `likelihoods.mixed_gaussian`. Goldens: `ftc_icm`, `ftc_lcm`. The Kronecker form (`output_dim > 1` with a shared input set) is not yet in the schema.

## Latent variable models (GP-LVM)

`models.gplvm` and `models.bayesian_gplvm` (CIP-0006) omit `data.X` and carry a `latent` block (`dim`, variational `mean` and `variance`, and prior). Inducing inputs live in the latent space (`inducing_inputs` width equals `latent.dim`). Runners that support GP-LVM declare the `bound`, `psi`, and `gradient` operations (`psi0`, `psi1`, `psi2`). Example: `examples/latent/bgplvm_rbf_ard.yaml`.

## Deep Gaussian processes

`models.deep_gp` (CIP-0008) replaces the top-level `kernel` with an ordered `layers` list and requires `inference: vi` and a `monte_carlo` block (`handling`: `analytic`, `frozen_noise`, or `standard_error`). Each layer specifies `output_dim`, `kernel`, `inducing` (`z`, `whitened`), `mean_map` (`type: linear`, `weight`), and per-output-dimension `variational` (`q_mean`, `q_chol`). Layer widths chain from `data.X` through each `output_dim` to `data.Y`. For multi-layer Monte Carlo verification, `x-query.frozen_eps` fixes the standard-normal draws so GPc, GPyTorch, and GPflux can be compared deterministically. Goldens: `examples/deep/deep_one_layer.yaml`, `examples/deep/deep_two_layer.yaml`.

## Approximations

`approximation` is an enumerated tag (`ftc`, `dtc`, `dtcvar`, `fitc`, `pitc`). A framework that cannot realise a tag must raise, not substitute. `frameworks/*.yaml` declares each framework's live-tested capabilities, and `registry/types.yaml` maps every portable tag to its native counterpart across frameworks.

## Extension fields

Unknown top-level fields are rejected. Use an `x-` prefix for experimental or metadata fields.

## Versioning

Bump `schema_version` when removing or renaming fields. Additive optional fields stay on 0.1 until 0.1 is tagged stable.

## Related

- GPc CIP-0016 / REQ-000A
- GPy `to_dict` / `from_dict`
- GPmat `gpDeconstruct` / `gpReconstruct`
- GPyTorch `state_dict`, GPflow `gpflow.utilities.parameter_dict`, GPJax `Module` pytrees (native persistence; none is portable across frameworks)
