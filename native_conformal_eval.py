"""
Conformal recalibration ON TOP of native-quantile models (the go/no-go decider).

native_quantile_eval.py showed that Chronos-Bolt and Chronos-2 are already close
to nominal at the PER-STEP level, which weakens the "self-consistency undercovers"
story for native-quantile models. But JOINT (all-H-days-at-once) coverage is still
far below nominal for them. This script tests whether the paper's conformal layer
fixes that -- i.e. whether the contribution survives, repositioned from per-step to
joint multi-horizon coverage.

For each model it runs, at every alpha:
  * naive        -- the model's own alpha/2, 1-alpha/2 quantiles (baseline)
  * cqr_joint    -- split CQR, max-over-horizon score (targets JOINT coverage)
  * cqr_perstep  -- split CQR calibrated per horizon step (targets per-step)
  * tracker      -- the updates.md §4.1 online quantile tracker on the median

and reports per-step coverage, JOINT coverage, and mean width, each with a
block-bootstrap-over-states 95% CI (updates.md §6). The tracker needs only the
median, so it is available even where the tail quantiles are out of the model's
trained range (e.g. Bolt at alpha=0.05, 0.10).

Base quantiles come from the cached HUB cubes written here (cal + test). Codebook
and Embed CQR do not apply (no token codebook).

Usage
-----
    python native_conformal_eval.py
    python native_conformal_eval.py --models chronos_2 --n-boot 2000
    python native_conformal_eval.py --device cpu
"""

import argparse
import os
from collections import deque

import numpy as np
import torch

from covid_dataset import (
    load_hosp_wide, split_wide, to_tensor_list,
    ALPHAS, HUB_QUANTILES, PID_LR, PID_TRAIL_W,
)
import conformal_lib as cl
from native_quantile_eval import (
    MODEL_IDS, CONTEXT_LEN, PRED_LEN, STRIDE, CACHE_DIR,
    hub_cube, load_pipeline, alpha_levels,
)
from cache_samples import make_windows_with_state

OUT_CSV = "native_conformal_results.csv"
MED_IDX = HUB_QUANTILES.index(0.5)
METHODS = ["naive", "cqr_joint", "cqr_perstep", "tracker"]


# ---------------------------------------------------------------------------
# Cube building / caching (cal + test, with state labels)
# ---------------------------------------------------------------------------

def get_cube(pipeline, ctx, fut, state, key, split):
    """Load a cached HUB cube with state labels, or build and cache it."""
    path = os.path.join(CACHE_DIR, f"native_{key}_{split}.npz")
    if os.path.exists(path):
        d = np.load(path)
        if "state_idx" in d.files and d["quantiles"].shape[0] == ctx.shape[0]:
            print(f"  [cache] {path}")
            return d["quantiles"], d["futures"], d["state_idx"]
    cube, in_range, interpolated, levels = hub_cube(pipeline, ctx)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(
        path, quantiles=cube, futures=np.asarray(fut, np.float32),
        state_idx=np.asarray(state, np.int32),
        in_range=in_range, trained_levels=np.asarray(levels, np.float32),
        hub_levels=np.asarray(HUB_QUANTILES, np.float32),
    )
    print(f"  [built] {path}  ({split}: {ctx.shape[0]} windows)")
    return cube, np.asarray(fut, np.float32), np.asarray(state, np.int32)


def base_at(cube, alpha):
    """(lo, hi) at alpha/2, 1-alpha/2, or None if either level is out of range."""
    lo_l, hi_l = alpha_levels(alpha)
    lo = cube[:, :, HUB_QUANTILES.index(lo_l)]
    hi = cube[:, :, HUB_QUANTILES.index(hi_l)]
    if np.isnan(lo).all() or np.isnan(hi).all():
        return None
    return lo, hi


# ---------------------------------------------------------------------------
# Conformal methods on native base quantiles
# ---------------------------------------------------------------------------

def _row_nanmax(a):
    out = np.full(a.shape[0], np.nan)
    ok = ~np.isnan(a).all(axis=1)
    out[ok] = np.nanmax(a[ok], axis=1)
    return out


def cqr_joint(cal_lo, cal_hi, cal_fut, test_lo, test_hi, alpha):
    scores = _row_nanmax(np.maximum(cal_lo - cal_fut, cal_fut - cal_hi))
    q = cl.conformal_quantile(scores, alpha)
    return test_lo - q, test_hi + q


def cqr_perstep(cal_lo, cal_hi, cal_fut, test_lo, test_hi, alpha):
    per = np.maximum(cal_lo - cal_fut, cal_fut - cal_hi)   # (N, H)
    lo, hi = test_lo.copy(), test_hi.copy()
    for h in range(per.shape[1]):
        q = cl.conformal_quantile(per[:, h], alpha)        # filters NaN internally
        lo[:, h] = test_lo[:, h] - q
        hi[:, h] = test_hi[:, h] + q
    return lo, hi


def tracker(cal_med, cal_fut, cal_state, test_med, test_fut, test_state,
            alpha, lr=PID_LR, w=PID_TRAIL_W):
    """
    updates.md §4.1 online quantile tracker on the native median, run per state
    in time order. Needs only the median, so it works at every alpha regardless
    of the model's tail-quantile range.
    """
    cal_scores_all = _row_nanmax(np.abs(cal_fut - cal_med))
    cal_scores_all = cal_scores_all[np.isfinite(cal_scores_all)]
    pooled_q0 = float(np.quantile(cal_scores_all, 1 - alpha)) if cal_scores_all.size else 1.0

    lo = np.empty_like(test_med)
    hi = np.empty_like(test_med)

    for s in np.unique(test_state):
        cs = _row_nanmax(np.abs(cal_fut[cal_state == s] - cal_med[cal_state == s]))
        cs = cs[np.isfinite(cs)]
        q0 = float(np.quantile(cs, 1 - alpha)) if cs.size else pooled_q0
        recent = deque(cs[-w:].tolist() if cs.size else [q0], maxlen=w)

        q = q0
        idx = np.where(test_state == s)[0]   # windows already in time order
        for i in idx:
            lo[i] = test_med[i] - q
            hi[i] = test_med[i] + q
            y = test_fut[i]
            valid = ~np.isnan(y)
            covered = bool(np.all((y[valid] >= lo[i][valid]) & (y[valid] <= hi[i][valid]))) if valid.any() else True
            err = 0.0 if covered else 1.0
            q = float(max(q + lr * max(recent) * (err - alpha), 0.0))
            recent.append(float(np.nanmax(np.abs(y - test_med[i]))) if valid.any() else q)
    return lo, hi


# ---------------------------------------------------------------------------
# Metrics + block bootstrap over states
# ---------------------------------------------------------------------------

def window_arrays(lo, hi, fut):
    """Per-window pieces for pooled/bootstrapped aggregation."""
    y = np.asarray(fut, float)
    valid = ~np.isnan(y)
    covered = (y >= lo) & (y <= hi)
    n_steps = valid.sum(1).astype(float)
    cov_steps = np.where(valid, covered, 0).sum(1).astype(float)
    joint = np.full(len(y), np.nan)
    width = np.full(len(y), np.nan)
    w = hi - lo
    for i in range(len(y)):
        if n_steps[i] > 0:
            joint[i] = float(covered[i][valid[i]].all())
            width[i] = float(w[i][valid[i]].mean())
    return cov_steps, n_steps, joint, width


def _agg(idx, cov_steps, n_steps, joint, width):
    denom = n_steps[idx].sum()
    ps = cov_steps[idx].sum() / denom if denom > 0 else np.nan
    jv = joint[idx]; jv = jv[~np.isnan(jv)]
    wv = width[idx]; wv = wv[~np.isnan(wv)]
    return ps, (jv.mean() if jv.size else np.nan), (wv.mean() if wv.size else np.nan)


def metrics_with_ci(lo, hi, fut, state, n_boot=1000, seed=0):
    cov_steps, n_steps, joint, width = window_arrays(lo, hi, fut)
    full = np.arange(len(fut))
    point = _agg(full, cov_steps, n_steps, joint, width)

    groups = [np.where(state == s)[0] for s in np.unique(state)]
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, 3))
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[p] for p in pick])
        boots[b] = _agg(idx, cov_steps, n_steps, joint, width)
    ci = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    names = ["per_step", "joint", "width"]
    return {names[k]: (float(point[k]), float(ci[0, k]), float(ci[1, k])) for k in range(3)}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_model(key, model_id, cal, test, device, n_boot):
    cal_ctx, cal_fut, cal_state = cal
    test_ctx, test_fut, test_state = test

    print(f"\n=== {key}  ({model_id}) ===")
    pipeline = load_pipeline(model_id, device)
    cal_cube, cal_fut, cal_state = get_cube(pipeline, cal_ctx, cal_fut, cal_state, key, "cal")
    test_cube, test_fut, test_state = get_cube(pipeline, test_ctx, test_fut, test_state, key, "test")

    cal_med = cal_cube[:, :, MED_IDX]
    test_med = test_cube[:, :, MED_IDX]

    rows = []
    for alpha in ALPHAS:
        cal_base = base_at(cal_cube, alpha)
        test_base = base_at(test_cube, alpha)
        base_ok = cal_base is not None and test_base is not None

        for method in METHODS:
            if method == "naive":
                if not base_ok:
                    rows.append(_narow(key, method, alpha)); continue
                lo, hi = test_base
            elif method == "cqr_joint":
                if not base_ok:
                    rows.append(_narow(key, method, alpha)); continue
                lo, hi = cqr_joint(cal_base[0], cal_base[1], cal_fut, test_base[0], test_base[1], alpha)
            elif method == "cqr_perstep":
                if not base_ok:
                    rows.append(_narow(key, method, alpha)); continue
                lo, hi = cqr_perstep(cal_base[0], cal_base[1], cal_fut, test_base[0], test_base[1], alpha)
            else:  # tracker -- median only, always available
                lo, hi = tracker(cal_med, cal_fut, cal_state, test_med, test_fut, test_state, alpha)

            m = metrics_with_ci(lo, hi, test_fut, test_state, n_boot=n_boot)
            rows.append(dict(
                model=key, method=method, alpha=alpha, nominal=round(1 - alpha, 2),
                per_step=round(m["per_step"][0], 4), per_step_lo=round(m["per_step"][1], 4), per_step_hi=round(m["per_step"][2], 4),
                joint=round(m["joint"][0], 4), joint_lo=round(m["joint"][1], 4), joint_hi=round(m["joint"][2], 4),
                width=round(m["width"][0], 2), width_lo=round(m["width"][1], 2), width_hi=round(m["width"][2], 2),
                available=True,
            ))

    # console view, emphasising joint coverage (the decider)
    print(f"  {'method':<12}{'alpha':>6}{'nom':>6}{'JOINT (95% CI)':>24}{'per-step':>12}{'width':>10}")
    for r in rows:
        if not r["available"]:
            print(f"  {r['method']:<12}{r['alpha']:>6.2f}{r['nominal']:>6.2f}{'NA (oob)':>24}{'--':>12}{'--':>10}")
        else:
            jci = f"{r['joint']:.3f} [{r['joint_lo']:.3f},{r['joint_hi']:.3f}]"
            print(f"  {r['method']:<12}{r['alpha']:>6.2f}{r['nominal']:>6.2f}{jci:>24}{r['per_step']:>12.3f}{r['width']:>10.2f}")
    return rows


def _narow(key, method, alpha):
    nan = float("nan")
    return dict(model=key, method=method, alpha=alpha, nominal=round(1 - alpha, 2),
                per_step=nan, per_step_lo=nan, per_step_hi=nan,
                joint=nan, joint_lo=nan, joint_hi=nan,
                width=nan, width_lo=nan, width_hi=nan, available=False)


def main(models, device, n_boot):
    import pandas as pd
    print("Loading COVID data ...")
    wide = load_hosp_wide()
    _, cal_wide, test_wide = split_wide(wide)
    cal = make_windows_with_state(to_tensor_list(cal_wide), CONTEXT_LEN, PRED_LEN, STRIDE)
    test = make_windows_with_state(to_tensor_list(test_wide), CONTEXT_LEN, PRED_LEN, STRIDE)
    cal = (cal[0], cal[1].numpy(), cal[2])
    test = (test[0], test[1].numpy(), test[2])
    print(f"  cal windows: {cal[0].shape[0]}   test windows: {test[0].shape[0]}")

    all_rows = []
    for key in models:
        all_rows += run_model(key, MODEL_IDS[key], cal, test, device, n_boot)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODEL_IDS), choices=list(MODEL_IDS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    main(args.models, args.device, args.n_boot)
