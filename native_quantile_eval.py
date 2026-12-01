"""
Native-quantile models on COVID hospitalization (updates.md §2 and the §8
"Table 1, stop and report" checkpoint).

Chronos-Bolt and Chronos-2 output prediction *quantiles* directly
(ForecastType.QUANTILES) instead of sample paths, so their naive /
self-consistency interval is simply the model's own alpha/2 and 1-alpha/2
quantiles -- no sampling, no calibration. This script produces that native
calibration table (per-step coverage, joint coverage, mean width) for the newer
models, to sit next to Chronos-T5's naive row before any conformal layer is run.

Spec points honored
--------------------
  * The forecast-hub quantile grid HUB_QUANTILES (23 levels) is requested and
    cached to disk for later metrics (WIS etc.).
  * We never extrapolate beyond a model's outermost trained quantile. Levels
    outside [min, max] of the model's training grid are stored as NaN, and any
    alpha whose alpha/2 or 1-alpha/2 falls outside that range is reported as
    NA rather than fabricated (updates.md §2 / §3).
  * Interpolation strictly *between* trained levels is allowed and logged.
  * Missing targets (NaN) are excluded from scoring and counted (updates.md §1.3).

Not in scope here (native/naive only): Codebook-CQR and Embed-CQR do not apply
to these models (no token codebook), and conformal CQR / the §4.1 PID tracker on
top of these quantiles is a separate step.

Usage
-----
    python native_quantile_eval.py
    python native_quantile_eval.py --models chronos_bolt_small
    python native_quantile_eval.py --device cpu
"""

import argparse
import os

import numpy as np
import torch
from chronos import BaseChronosPipeline

from covid_dataset import (
    load_hosp_wide,
    split_wide,
    to_tensor_list,
    make_all_windows,
    ALPHAS,
    HUB_QUANTILES,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_IDS = {
    "chronos_bolt_small": "amazon/chronos-bolt-small",
    "chronos_2":          "amazon/chronos-2",
}
CONTEXT_LEN = 60
PRED_LEN    = 14
STRIDE      = 7
BATCH_SIZE  = 32

CACHE_DIR = "cache"
OUT_CSV   = "native_quantile_results.csv"


# Half-levels we actually need for the interval at each alpha, all of which are
# present in HUB_QUANTILES by construction.
def alpha_levels(alpha):
    return round(alpha / 2.0, 4), round(1.0 - alpha / 2.0, 4)


# ---------------------------------------------------------------------------
# Quantile extraction (per-model dispatch on the return shape)
# ---------------------------------------------------------------------------

def trained_levels(pipeline) -> list:
    """The quantile levels the model was trained to emit, as plain floats."""
    q = pipeline.quantiles
    if isinstance(q, torch.Tensor):
        q = q.detach().cpu().tolist()
    return [float(x) for x in q]


def predict_quantile_cube(pipeline, contexts: torch.Tensor, levels: list) -> np.ndarray:
    """
    Run a native-quantile pipeline and return quantiles at `levels`.

    Handles the two different return conventions in the chronos package:
      * Chronos-Bolt returns a single tensor (B, H, len(levels)).
      * Chronos-2 returns a list of (n_variates, H, len(levels)) tensors, one
        per input series; for our univariate windows n_variates == 1.

    Returns
    -------
    cube : (N, H, len(levels)) float32
    """
    is_chronos2 = type(pipeline).__name__ == "Chronos2Pipeline"
    out = []
    for start in range(0, contexts.shape[0], BATCH_SIZE):
        batch = contexts[start : start + BATCH_SIZE]

        if is_chronos2:
            # pass a list of 1-D series; get back a list of (1, H, Q) tensors
            series = [batch[i] for i in range(batch.shape[0])]
            q_list, _ = pipeline.predict_quantiles(
                series, prediction_length=PRED_LEN, quantile_levels=levels
            )
            q = torch.stack([t.squeeze(0) for t in q_list], dim=0)   # (B, H, Q)
        else:
            q, _ = pipeline.predict_quantiles(
                batch, prediction_length=PRED_LEN, quantile_levels=levels
            )  # (B, H, Q)

        out.append(q.detach().to(torch.float32).cpu().numpy())

    return np.concatenate(out, axis=0)


def hub_cube(pipeline, contexts: torch.Tensor):
    """
    Build the full HUB_QUANTILES cube (N, H, 23) for a native-quantile model,
    with NaN in any column whose level falls outside the model's trained range
    (no extrapolation, per spec).

    Returns (cube, in_range_mask, interpolated_mask, levels_trained).
    """
    levels_trained = trained_levels(pipeline)
    lo_t, hi_t = min(levels_trained), max(levels_trained)
    trained_set = set(round(x, 6) for x in levels_trained)

    in_range = [lo_t <= q <= hi_t for q in HUB_QUANTILES]
    req = [q for q, ok in zip(HUB_QUANTILES, in_range) if ok]

    got = predict_quantile_cube(pipeline, contexts, req)   # (N, H, len(req))

    N, H, _ = got.shape
    cube = np.full((N, H, len(HUB_QUANTILES)), np.nan, dtype=np.float32)
    j = 0
    interpolated = []
    for i, (q, ok) in enumerate(zip(HUB_QUANTILES, in_range)):
        if ok:
            cube[:, :, i] = got[:, :, j]
            interpolated.append(round(q, 6) not in trained_set)
            j += 1
        else:
            interpolated.append(False)
    return cube, np.array(in_range), np.array(interpolated), levels_trained


# ---------------------------------------------------------------------------
# Native interval + metrics
# ---------------------------------------------------------------------------

def naive_interval(cube: np.ndarray, alpha: float):
    """
    Native self-consistency interval at `alpha` from a HUB cube.

    Returns (lo, hi) each (N, H), or None when either required level lies
    outside the model's trained range (its column is all-NaN).
    """
    lo_lvl, hi_lvl = alpha_levels(alpha)
    i_lo = HUB_QUANTILES.index(lo_lvl)
    i_hi = HUB_QUANTILES.index(hi_lvl)
    lo = cube[:, :, i_lo]
    hi = cube[:, :, i_hi]
    if np.isnan(lo).all() or np.isnan(hi).all():
        return None
    return lo, hi


def coverage_metrics(lo, hi, futures):
    """
    NaN-aware per-step and joint coverage plus mean width. Steps whose target is
    NaN are excluded from scoring (updates.md §1.3); a window is jointly covered
    if all of its non-NaN steps are covered.
    """
    y = np.asarray(futures, dtype=float)
    valid = ~np.isnan(y)
    covered = (y >= lo) & (y <= hi)

    per_step = float(covered[valid].mean()) if valid.any() else float("nan")

    # joint: all valid steps in the window covered (windows with no valid step
    # are dropped from the joint denominator)
    win_has_valid = valid.any(axis=1)
    win_joint = np.array([
        bool(covered[i][valid[i]].all()) for i in range(len(y)) if win_has_valid[i]
    ])
    joint = float(win_joint.mean()) if win_joint.size else float("nan")

    width = float((hi - lo)[valid].mean()) if valid.any() else float("nan")
    n_nan_steps = int((~valid).sum())
    return per_step, joint, width, n_nan_steps


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def load_pipeline(model_id, device):
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return BaseChronosPipeline.from_pretrained(
        model_id, device_map=device, torch_dtype=dtype
    )


def run_model(key, model_id, test_ctx, test_fut, device):
    print(f"\n=== {key}  ({model_id}) ===")
    pipeline = load_pipeline(model_id, device)

    cube, in_range, interpolated, levels = hub_cube(pipeline, test_ctx)
    print(f"  trained quantile levels ({len(levels)}): {levels}")
    oob = [q for q, ok in zip(HUB_QUANTILES, in_range) if not ok]
    if oob:
        print(f"  out-of-range HUB levels (stored NaN, no extrapolation): {oob}")
    interp_levels = [q for q, it in zip(HUB_QUANTILES, interpolated) if it]
    if interp_levels:
        print(f"  interpolated between trained levels: {interp_levels}")

    # cache the cube for later metrics (WIS, conformal-on-top, ...)
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"native_{key}_test.npz")
    np.savez_compressed(
        cache_path,
        quantiles=cube,                                  # (N, H, 23), NaN out-of-range
        hub_levels=np.asarray(HUB_QUANTILES, dtype=np.float32),
        in_range=in_range,
        trained_levels=np.asarray(levels, dtype=np.float32),
        futures=np.asarray(test_fut, dtype=np.float32),
    )
    print(f"  cached cube -> {cache_path}")

    rows = []
    print(f"  {'alpha':>6} {'nominal':>8} {'cov':>7} {'joint':>7} {'width':>10} {'status':>10}")
    for alpha in ALPHAS:
        res = naive_interval(cube, alpha)
        if res is None:
            print(f"  {alpha:>6.2f} {1-alpha:>8.0%} {'--':>7} {'--':>7} {'--':>10} {'NA(oob)':>10}")
            rows.append(dict(model=key, alpha=alpha, nominal=round(1 - alpha, 2),
                             coverage=np.nan, joint_coverage=np.nan, width=np.nan,
                             available=False, n_nan_steps=np.nan))
            continue
        lo, hi = res
        cov, joint, width, n_nan = coverage_metrics(lo, hi, test_fut)
        print(f"  {alpha:>6.2f} {1-alpha:>8.0%} {cov:>7.3f} {joint:>7.3f} {width:>10.2f} {'ok':>10}")
        rows.append(dict(model=key, alpha=alpha, nominal=round(1 - alpha, 2),
                         coverage=round(cov, 4), joint_coverage=round(joint, 4),
                         width=round(width, 2), available=True, n_nan_steps=n_nan))
    return rows


def main(models, device):
    print("Loading COVID data ...")
    wide = load_hosp_wide()
    _, _, test_wide = split_wide(wide)
    test_ctx, test_fut = make_all_windows(
        to_tensor_list(test_wide), CONTEXT_LEN, PRED_LEN, stride=STRIDE
    )
    test_fut = test_fut.numpy()
    print(f"  test windows: {test_ctx.shape[0]}")

    import pandas as pd
    all_rows = []
    for key in models:
        all_rows += run_model(key, MODEL_IDS[key], test_ctx, test_fut, device)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODEL_IDS),
                   choices=list(MODEL_IDS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    main(args.models, args.device)
