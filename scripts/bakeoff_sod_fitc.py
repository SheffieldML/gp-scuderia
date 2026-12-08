#!/usr/bin/env python3
"""CIP-000F Slice 1: GPy SoD / FITC / Hybrid trained bake-off (CWM-style).

    .venv-gpy/bin/python scripts/bakeoff_sod_fitc.py --smoke
    .venv-gpy/bin/python scripts/bakeoff_sod_fitc.py --out results/bakeoff.json

Does not extend the runner ``fit`` contract. Timing is informational and must not gate CI.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))

import GPy  # noqa: E402
from gp_scuderia.gpy_adapter import to_wire  # noqa: E402
from gp_scuderia import dump  # noqa: E402


LOG2PI = np.log(2.0 * np.pi)


def _make_kernel(input_dim: int, lengthscale: float, variance: float) -> GPy.kern.Kern:
    return GPy.kern.RBF(input_dim, variance=variance, lengthscale=lengthscale, ARD=True)


def _init_noise(y: np.ndarray) -> float:
    v = float(np.var(y))
    return max(1e-3 * v, 1e-6)


def make_sod(X: np.ndarray, Y: np.ndarray, idx: np.ndarray, lengthscale: float, variance: float):
    kern = _make_kernel(X.shape[1], lengthscale, variance)
    m = GPy.models.GPRegression(X[idx], Y[idx], kernel=kern, noise_var=_init_noise(Y))
    return m


def make_fitc(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, lengthscale: float, variance: float):
    kern = _make_kernel(X.shape[1], lengthscale, variance)
    m = GPy.models.SparseGPRegression(X, Y, kernel=kern, Z=Z.copy())
    m.inference_method = GPy.inference.latent_function_inference.FITC()
    m.Gaussian_noise.variance = _init_noise(Y)
    m.Z.fix()
    m.parameters_changed()
    return m


def copy_hypers(src, dst) -> None:
    """Copy kernel and Gaussian noise parameters from src onto dst (shapes must match)."""
    dst.kern.variance = float(src.kern.variance.values)
    dst.kern.lengthscale = np.asarray(src.kern.lengthscale.values, float).copy()
    dst.Gaussian_noise.variance = float(src.Gaussian_noise.variance.values)
    dst.parameters_changed()


def optimize(model, max_iters: int) -> float:
    t0 = time.perf_counter()
    model.optimize(optimizer="lbfgs", messages=False, max_iters=max_iters)
    return time.perf_counter() - t0


def predict_mean_var(model, Xnew: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, var = model.predict(Xnew)
    return np.asarray(mu, float).ravel(), np.asarray(var, float).ravel()


def metrics(y: np.ndarray, mu: np.ndarray, var: np.ndarray, y_train: np.ndarray) -> dict[str, float]:
    """SMSE / MSLL (GPML-style) plus NLPD and RMSE (CIP-0004)."""
    y = np.asarray(y, float).ravel()
    mu = np.asarray(mu, float).ravel()
    var = np.maximum(np.asarray(var, float).ravel(), 1e-12)
    err2 = (y - mu) ** 2
    var_y = float(np.var(y))
    if var_y < 1e-12:
        var_y = 1.0
    smse = float(np.mean(err2) / var_y)
    nll = 0.5 * LOG2PI + 0.5 * np.log(var) + 0.5 * err2 / var
    nlpd = float(np.mean(nll))
    # Baseline: Gaussian with training mean/variance (standardised log loss).
    my = float(np.mean(y_train))
    sy = float(np.var(y_train))
    if sy < 1e-12:
        sy = 1.0
    nll_base = 0.5 * LOG2PI + 0.5 * np.log(sy) + 0.5 * (y - my) ** 2 / sy
    msll = float(np.mean(nll - nll_base))
    rmse = float(np.sqrt(np.mean(err2)))
    return {"smse": smse, "msll": msll, "nlpd": nlpd, "rmse": rmse}


def time_predict(model, Xnew: np.ndarray, repeats: int = 3) -> tuple[np.ndarray, np.ndarray, float]:
    # Warm once, then median of repeats (includes predictive variance).
    predict_mean_var(model, Xnew)
    times = []
    mu = var = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        mu, var = predict_mean_var(model, Xnew)
        times.append(time.perf_counter() - t0)
    return mu, var, float(np.median(times)) / max(len(Xnew), 1)


def synthetic_task(name: str, n_train: int, n_test: int, d: int, noise: float, seed: int):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_train + n_test, d))
    # Draw from an isotropic SE-like process via a dense prior sample on a subsample,
    # then nearest-neighbour interpolation in feature space is too heavy; use a fixed
    # RBF expansion on random centres (finite-rank GP prior) so SE-ARD is a good model.
    m_centres = min(64, n_train)
    centres = rng.normal(size=(m_centres, d))
    ls = 1.0
    Kx = np.exp(-0.5 * ((X[:, None, :] - centres[None, :, :]) ** 2).sum(-1) / ls**2)
    w = rng.normal(size=(m_centres,))
    f = Kx @ w
    y = f + rng.normal(scale=np.sqrt(noise), size=len(f))
    Xtr, Xte = X[:n_train], X[n_train:]
    ytr, yte = y[:n_train, None], y[n_train:, None]
    return {
        "name": name,
        "X_train": Xtr,
        "Y_train": ytr,
        "X_test": Xte,
        "Y_test": yte,
        "lengthscale": 1.0,
        "variance": 1.0,
    }


def real_standin_task(n_train: int, n_test: int, seed: int):
    """SARCOS-like stand-in: higher-d regression with mild nonlinearity (no external download)."""
    rng = np.random.default_rng(seed)
    d = 8
    X = rng.uniform(-1.0, 1.0, size=(n_train + n_test, d))
    f = (
        np.sin(2.0 * X[:, 0])
        + 0.5 * X[:, 1] ** 2
        + 0.3 * X[:, 2] * X[:, 3]
        + 0.1 * np.sum(X[:, 4:], axis=1)
    )
    y = f + rng.normal(scale=0.1, size=len(f))
    return {
        "name": "standin_d8",
        "X_train": X[:n_train],
        "Y_train": y[:n_train, None],
        "X_test": X[n_train:],
        "Y_test": y[n_train:, None],
        "lengthscale": 0.5,
        "variance": 1.0,
    }


def task_suite(smoke: bool):
    if smoke:
        return [
            synthetic_task("smoke_d2", n_train=80, n_test=40, d=2, noise=1e-3, seed=0),
            real_standin_task(n_train=80, n_test=40, seed=1),
        ]
    return [
        synthetic_task("synth_d2", n_train=2048, n_test=512, d=2, noise=1e-3, seed=10),
        synthetic_task("synth_d8", n_train=2048, n_test=512, d=8, noise=1e-2, seed=11),
        real_standin_task(n_train=2048, n_test=512, seed=12),
    ]


def m_grid(n_train: int, smoke: bool) -> list[int]:
    if smoke:
        cand = [8, 16, 32]
    else:
        cand = [16, 32, 64, 128, 256, 512]
    return [m for m in cand if m < n_train]


def run_one(
    method: str,
    task: dict[str, Any],
    m: int,
    seed: int,
    max_iters: int,
    dump_dir: pathlib.Path | None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    X, Y = task["X_train"], task["Y_train"]
    Xte, Yte = task["X_test"], task["Y_test"]
    idx = rng.choice(len(X), size=m, replace=False)
    Z = X[idx]
    ls0, var0 = float(task["lengthscale"]), float(task["variance"])

    if method == "sod":
        model = make_sod(X, Y, idx, ls0, var0)
        train_s = optimize(model, max_iters)
    elif method == "fitc":
        model = make_fitc(X, Y, Z, ls0, var0)
        train_s = optimize(model, max_iters)
    elif method == "hybrid":
        sod = make_sod(X, Y, idx, ls0, var0)
        train_s = optimize(sod, max_iters)
        model = make_fitc(X, Y, Z, ls0, var0)
        copy_hypers(sod, model)
        # One FITC precompute / numerical refresh only (no further hyper search).
        t1 = time.perf_counter()
        model.parameters_changed()
        _ = model.log_likelihood()
        train_s += time.perf_counter() - t1
    else:
        raise ValueError(method)

    mu, var, test_s_per = time_predict(model, Xte)
    scores = metrics(Yte, mu, var, Y)
    row = {
        "task": task["name"],
        "method": method,
        "m": int(m),
        "n_train": int(len(X)),
        "n_test": int(len(Xte)),
        "input_dim": int(X.shape[1]),
        "seed": int(seed),
        "max_iters": int(max_iters),
        "hyperparameter_learning_seconds": float(train_s),
        "test_seconds_per_point": float(test_s_per),
        **scores,
    }
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        path = dump_dir / f"{task['name']}_{method}_m{m}_s{seed}.yaml"
        try:
            dump(to_wire(model), path)
            row["wire_dump"] = str(path)
        except Exception as exc:  # noqa: BLE001 — bake-off must continue if export fails
            row["wire_dump_error"] = str(exc)
    return row


def write_outputs(rows: list[dict[str, Any]], out: pathlib.Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": "cip000F.bakeoff.v1", "rows": rows}, indent=2) + "\n")
    csv_path = out.with_suffix(".csv")
    if not rows:
        csv_path.write_text("")
        return
    keys = list(rows[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="tiny deterministic suite")
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/bakeoff_sod_fitc.json"))
    p.add_argument("--max-iters", type=int, default=None, help="optimiser iteration budget")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--methods", nargs="+", default=["sod", "fitc", "hybrid"],
                   choices=["sod", "fitc", "hybrid"])
    p.add_argument("--dump-wire", type=pathlib.Path, default=None,
                   help="directory for optional fitted wire YAML dumps")
    args = p.parse_args(argv)

    max_iters = args.max_iters if args.max_iters is not None else (25 if args.smoke else 100)
    seeds = args.seeds if args.seeds is not None else ([0] if args.smoke else [0, 1, 2])
    tasks = task_suite(args.smoke)
    rows: list[dict[str, Any]] = []

    for task in tasks:
        for m in m_grid(len(task["X_train"]), args.smoke):
            for seed in seeds:
                for method in args.methods:
                    row = run_one(method, task, m, seed, max_iters, args.dump_wire)
                    rows.append(row)
                    print(
                        f"{row['task']} {row['method']} m={row['m']} seed={row['seed']} "
                        f"nlpd={row['nlpd']:.4f} smse={row['smse']:.4f} "
                        f"train_s={row['hyperparameter_learning_seconds']:.3f}",
                        flush=True,
                    )

    write_outputs(rows, args.out)
    print(f"wrote {args.out} and {args.out.with_suffix('.csv')} ({len(rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
