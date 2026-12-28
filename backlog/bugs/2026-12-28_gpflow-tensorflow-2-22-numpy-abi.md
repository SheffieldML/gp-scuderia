---
id: "2026-12-28_gpflow-tensorflow-2-22-numpy-abi"
title: "GPflow and GPflux crash with TensorFlow 2.22 and NumPy 1.26"
status: "Completed"
priority: "Medium"
created: "2026-12-28"
last_updated: "2026-12-28"
category: "bugs"
related_cips: ["0003"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ci
- gpflow
- gpflux
- upstream
---

# Task: GPflow and GPflux crash with TensorFlow 2.22 and NumPy 1.26

## Description

In the scheduled `conformance` run of 2026-12-28
(https://github.com/SheffieldML/gp-scuderia/actions/runs/52231102760, commit 2b8878a), every golden that
the `gpflow, latest` and `gpflux, latest` jobs reached TensorFlow with ended in
`runner crashed (rc=-11)`, a segmentation fault. The pinned jobs passed.

### Cause

TensorFlow 2.22 needs the NumPy 2 C API but still declares `numpy>=1.26.0`:

- TensorFlow commit
  [d40d5b2](https://github.com/tensorflow/tensorflow/commit/d40d5b251c97e3845fd2136605c6137e6eedf912)
  (2026-08-27) sets `NPY_TARGET_VERSION` to `NPY_2_0_API_VERSION`. It is in 2.22.0 and 2.22.1, not 2.21.0.
- GPflow 2.11.3 requires `numpy<2`, so pip installs NumPy 1.26.4 beside TensorFlow 2.22.1 without a conflict.
- `import tensorflow` then prints "module was compiled against NumPy C-API version 0x12 (NumPy 2.0) but the
  running NumPy has C-API version 0x11" and carries on. The first conversion of an ndarray to a tensor crashes.

The adapters are not at fault. This is enough to crash with those two versions:

```python
import numpy as np, tensorflow as tf
tf.constant(np.ones(3))
```

### Evidence

`examples/ftc_rbf_white.json` through the GPflow adapter, Python 3.11 on macOS arm64. Each row differs from
`ci/pinned-gpflow.txt` only as shown:

| Change from the pinned versions | Result |
|---|---|
| none (TensorFlow 2.21.0, NumPy 1.26.4) | runs |
| gpflow 2.11.3 | runs |
| keras 3.16.0 | runs |
| TensorFlow 2.22.0, tf-keras 2.22.0 | segmentation fault |
| TensorFlow 2.22.1, tf-keras 2.22.0 | segmentation fault |
| all latest, as in CI | segmentation fault |
| all latest, with NumPy 2.4.6 forced over GPflow's limit | runs |

`compare.py gpflux` with the latest versions also crashes on macOS on the same two goldens as in CI,
`deep_one_layer` and `deep_two_layer`.

tf-keras has to move with TensorFlow, but the example above does not use it. The crash was not rerun on Linux.
The CI jobs have the same versions and signal, and the gpflow job's truncated stderr ends with the same message.

The failed `report` job is only a consequence: `scripts/report.py` exits 1 when any result is unexpected, and
the crashes were the only unexpected results.

### Upstream

- No TensorFlow issue about this was found on 2026-12-28. Other projects have hit it and pinned TensorFlow, for
  example https://github.com/evo-design/proto-tools/pull/200 and
  https://github.com/tue-robotics/image_recognition/pull/304.
- TensorFlow's `master` declares `numpy >= 2.0.0` since
  [407aa32](https://github.com/tensorflow/tensorflow/commit/407aa32e0a407d2fd7a7849300a8e1c66f7d9874)
  (2026-12-10, for ml_dtypes 0.7.0). The `r2.22` branch does not.
- GPflow's NumPy 2 support is open: https://github.com/GPflow/GPflow/issues/2167 and the draft
  https://github.com/GPflow/GPflow/pull/2120.

A later TensorFlow release will not fix the `latest` jobs by itself. While GPflow requires `numpy<2`, pip will
pass over a release that needs NumPy 2 and may choose 2.22 again, because its metadata is wrong.

## Proposed fix

1. In `ci/latest-gpflow.txt` and `ci/latest-gpflux.txt` (also read by the `deep` workflow), replace
   `tensorflow` with `tensorflow!=2.22.*` and a comment pointing here. This resolves to TensorFlow 2.21.0 and
   tf-keras 2.21.0 today, and moves to a newer TensorFlow without another edit once GPflow accepts NumPy 2.
   `tensorflow<2.22` would hold the jobs back until someone removed it. Tried on macOS with the other packages
   at their latest versions: `compare.py` passes for both frameworks (GPflow 7 goldens compared, GPflux 2, no
   mismatches or errors).
2. In `launch` (`python/gp_scuderia/cli/harness.py`), keep the start of stderr as well as the last 300
   characters. Here the truncation cut off the line that named the cause.
3. Report the wrong `numpy` requirement in 2.22 to TensorFlow (needs Neil's approval).

Forcing NumPy 2 in the `latest` jobs is not proposed: it would test a combination that GPflow does not support.

## Acceptance Criteria

- [x] The `gpflow, latest` and `gpflux, latest` jobs run every golden without a crash on Linux
- [x] No tolerance or expected outcome is changed
- [x] A crash message in the results shows the start and the end of stderr
- [x] Decision recorded on reporting the fault to TensorFlow

## Related

- CIP: 0003

## Progress Updates

### 2026-12-28

Task created with the cause identified. No fix applied.

Proposed fixes 1 and 2 applied. `launch` now keeps the first 1500 and last 300 characters of stderr, and
`scripts/check_runner_contract.py` checks it; that check fails with the old truncation.

Tested on macOS arm64 with environments installed by pip from the CI files:

- New `ci/latest-gpflow.txt` and `ci/latest-gpflux.txt`: both resolve to TensorFlow 2.21.0. `compare.py` compares
  7 goldens for GPflow and 2 for GPflux, with no mismatches or errors.
- Old `ci/latest-gpflow.txt` (TensorFlow 2.22.1): the same 14 goldens still crash, and every message now
  includes the NumPy C-API line.

Still open: a run of the `latest` jobs on Linux, which only scheduled and manual runs include, and the decision on
reporting the fault to TensorFlow.

Completed. Merged in https://github.com/SheffieldML/gp-scuderia/pull/30. The `gpflow, latest` and `gpflux, latest`
jobs passed on Linux in https://github.com/SheffieldML/gp-scuderia/actions/runs/52322672720, with TensorFlow 2.21.0
and NumPy 1.26.4: 7 and 2 goldens compared, with no mismatches or errors.

Decision (Neil): do not report the fault to TensorFlow.
