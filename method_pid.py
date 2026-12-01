"""
Conformal PID Control — Angelopoulos, Candès, Tibshirani (2023).
https://arxiv.org/abs/2307.16895

Online adaptive conformal prediction. A PI controller adjusts the effective
miscoverage rate α_t at every step based on running coverage error:

    err_t  = α - 1{y_t ∉ Ĉ_t}          # +α if covered, α-1 if not
    α_{t+1} = clamp(α_t + K_I * err_t, ε, 1-ε)

Intuition:
  - If we keep covering → err_t = α > 0 → α_t grows → intervals narrow.
  - If we miss       → err_t = α - 1 < 0 → α_t shrinks → intervals widen.
  - At steady state the coverage equals the nominal rate (1 - α).

This is fully model-agnostic: Chronos is just the base forecaster providing
a predictive distribution. The PID controller operates on coverage errors only.

Key differences from method_naive.py:
  - α_t is NOT fixed; it adapts online after every non-overlapping window.
  - Calibration set is used only to warm-start α_0 (a stable starting point).
  - Has a formal asymptotic coverage guarantee under mild mixing conditions.

Usage:
    python method_pid.py
"""

import numpy as np
import torch
from chronos import BaseChronosPipeline

from covid_dataset import load_hosp_wide, split_wide, to_tensor_list, make_all_windows

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_ID    = "amazon/chronos-t5-small"
CONTEXT_LEN = 60
PRED_LEN    = 14
NUM_SAMPLES = 200   # updates.md §2/§3
BATCH_SIZE  = 32
ALPHAS      = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]   # updates.md §4

# ---------------------------------------------------------------------------
# Quantile tracker step size (updates.md §4.1)
#
# This is the P-term only (a quantile tracker), not the full PID controller:
# no integrator, no scorecaster. The submission's absolute step size of 0.005
# (K_I below) is in raw admission units, which over the whole test set moves the
# band by well under one admission and so freezes the controller. We replace it
# with a data-scaled step size:
#
#     eta_t = LR * B_hat_t ,   B_hat_t = max of the last TRAIL_W observed scores
#
# LR = 0.1 is reported in the main table; {0.01, 0.5} go in the appendix sweep.
# ---------------------------------------------------------------------------
LR       = 0.1
TRAIL_W  = 8
LR_SWEEP = [0.1, 0.01, 0.5]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_samples_batched(
    pipeline: BaseChronosPipeline,
    contexts: torch.Tensor,
    pred_len: int,
    num_samples: int,
    batch_size: int,
) -> np.ndarray:
    """
    Run Chronos on all contexts and return raw samples.

    Returns
    -------
    samples : (N, num_samples, pred_len)
    """
    all_samples = []
    for start in range(0, contexts.shape[0], batch_size):
        batch = contexts[start : start + batch_size]
        s = pipeline.predict(batch, prediction_length=pred_len, num_samples=num_samples)
        all_samples.append(s.numpy())
    return np.concatenate(all_samples, axis=0)   # (N, num_samples, pred_len)


def samples_to_interval(samples: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert samples to prediction interval given a (possibly adapted) alpha.

    Parameters
    ----------
    samples : (N, num_samples, pred_len)  or  (num_samples, pred_len) for single window
    alpha   : scalar effective miscoverage rate at this step

    Returns
    -------
    lo, hi : each (N, pred_len) or (pred_len,)
    """
    lo = np.quantile(samples, alpha / 2,       axis=-2)
    hi = np.quantile(samples, 1 - alpha / 2,   axis=-2)
    return lo, hi


# ---------------------------------------------------------------------------
# Warm-start: initialise α_0 from calibration residuals
# ---------------------------------------------------------------------------

def warmstart_alpha(
    pipeline: BaseChronosPipeline,
    cal_tensors: list,
    train_wide,
    alpha: float,
) -> float:
    """
    Estimate a good starting α from the calibration set.

    We predict each calibration window (context drawn from *training* history
    + calibration prefix), observe the calibration future, and find the α_0
    such that the empirical coverage on calibration is exactly (1 - α).

    Returns
    -------
    alpha_0 : float  (same as alpha if calibration is skipped or errors occur)
    """
    cal_ctx, cal_fut = make_all_windows(cal_tensors, CONTEXT_LEN, PRED_LEN, stride=PRED_LEN)
    if cal_ctx.shape[0] == 0:
        return alpha

    samples = get_samples_batched(pipeline, cal_ctx, PRED_LEN, NUM_SAMPLES, BATCH_SIZE)
    # (N, num_samples, pred_len)

    # use median as point forecast; compute max absolute error across horizon
    median = np.median(samples, axis=1)              # (N, pred_len)
    errors = np.abs(cal_fut.numpy() - median).max(axis=1)  # (N,)  worst-case error per window

    # Warm start q_0 = (1-alpha) empirical quantile of the calibration scores
    # (updates.md §4.1). The calibration scores themselves are returned so the
    # caller can seed the trailing window B_hat with burn-in scores.
    q0 = float(np.quantile(errors, 1 - alpha))
    return alpha, q0, errors


# ---------------------------------------------------------------------------
# Online conformal PID over the test period (per state)
# ---------------------------------------------------------------------------

def run_pid_one_state(
    pipeline: BaseChronosPipeline,
    full_series: torch.Tensor,
    test_start_idx: int,
    alpha: float,
    q0: float,
    cal_scores=None,
    lr: float = LR,
    trail_w: int = TRAIL_W,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run the online quantile tracker (updates.md §4.1) for a single state.

    We process non-overlapping windows of length pred_len through the test
    period. Because windows do not overlap and are visited in time order, a
    window's whole horizon is observed before the next forecast is made, so the
    delayed-feedback requirement of §4.1 is satisfied without an explicit queue.

    After each window we observe the truth, score it, and update the half-width:

        e_t     = max_h |y_th - m_th|                 # score (abs residual)
        err_t   = 1{not all steps covered}            # 1 on a miss, else 0
        eta_t   = lr * B_hat_t                         # B_hat_t = max of last w scores
        q_{t+1} = max(q_t + eta_t * (err_t - alpha), 0)

    The trailing-window maximum B_hat_t is seeded with the calibration scores
    (`cal_scores`) as burn-in, as specified in §4.1.

    Parameters
    ----------
    full_series   : 1D tensor, the full time series for this state
    test_start_idx: index into full_series where the test period begins
    alpha         : nominal miscoverage rate
    q0            : warm-start half-width (= (1-alpha) quantile of cal scores)
    cal_scores    : calibration scores used to seed the trailing window
    lr            : learning rate (0.1 main table; 0.01/0.5 appendix)
    trail_w       : trailing-window length w for B_hat_t

    Returns
    -------
    lo_all  : (N_windows, pred_len)
    hi_all  : (N_windows, pred_len)
    covered : (N_windows,) bool  — whether all pred_len steps were inside the interval
    """
    from collections import deque

    T = len(full_series)
    lo_all, hi_all, covered_all = [], [], []

    # Trailing window of the last `trail_w` observed scores, seeded with
    # calibration burn-in so eta_t is well defined from the first step.
    if cal_scores is not None and len(cal_scores) > 0:
        seed = np.asarray(cal_scores, dtype=float)
        seed = seed[np.isfinite(seed)][-trail_w:]
        recent = deque(seed.tolist(), maxlen=trail_w)
    else:
        recent = deque([q0], maxlen=trail_w)

    q = q0          # current interval half-width
    t = test_start_idx

    while t + CONTEXT_LEN + PRED_LEN <= T:
        context = full_series[t : t + CONTEXT_LEN].unsqueeze(0)   # (1, context_len)
        future  = full_series[t + CONTEXT_LEN : t + CONTEXT_LEN + PRED_LEN].numpy()

        # Chronos samples → median point forecast
        samples = pipeline.predict(context, prediction_length=PRED_LEN, num_samples=NUM_SAMPLES)
        # samples: (1, num_samples, pred_len)
        median = np.median(samples[0].numpy(), axis=0)  # (pred_len,)

        # symmetric interval around the median
        lo = median - q
        hi = median + q

        lo_all.append(lo)
        hi_all.append(hi)

        # coverage check: all pred_len steps inside the interval
        covered = bool(np.all((future >= lo) & (future <= hi)))
        covered_all.append(covered)

        # Data-scaled quantile-tracker update (§4.1):
        #   eta_t = lr * (max score over the last w observed scores)
        #   q increases on a miss (err_t=1), decreases when covered (err_t=0)
        err   = 0.0 if covered else 1.0
        b_hat = max(recent) if len(recent) else q0
        eta_t = lr * b_hat
        q     = float(max(q + eta_t * (err - alpha), 0.0))

        # observe this window's score and push it into the trailing window
        recent.append(float(np.nanmax(np.abs(future - median))))

        t += PRED_LEN   # non-overlapping windows

    if not lo_all:
        return np.empty((0, PRED_LEN)), np.empty((0, PRED_LEN)), np.array([], dtype=bool)

    return np.stack(lo_all), np.stack(hi_all), np.array(covered_all)


# ---------------------------------------------------------------------------
# Run across all states
# ---------------------------------------------------------------------------

def run_pid(
    pipeline: BaseChronosPipeline,
    wide,
    train_wide,
    cal_wide,
    test_wide,
    alpha: float,
) -> dict:
    """
    Run conformal PID over all states and return aggregated metrics.
    """
    # Warm-start q0 from calibration set (use cal tensors with training prefix)
    cal_tensors = to_tensor_list(cal_wide)
    _, q0, cal_scores = warmstart_alpha(pipeline, cal_tensors, train_wide, alpha)
    print(f"  α={alpha:.2f}  warm-start q0={q0:.2f}  (lr={LR}, w={TRAIL_W})")

    # Figure out where the test period starts in the full (train+cal+test) series
    n_train_cal = len(train_wide) + len(cal_wide)

    all_lo, all_hi, all_covered = [], [], []

    states = wide.columns.tolist()
    for state in states:
        series = torch.tensor(wide[state].values.astype("float32"))

        lo, hi, covered = run_pid_one_state(
            pipeline, series, n_train_cal, alpha, q0, cal_scores=cal_scores
        )

        if len(covered) == 0:
            continue

        all_lo.append(lo)
        all_hi.append(hi)
        all_covered.append(covered)

    all_lo      = np.concatenate(all_lo)       # (N_total, pred_len)
    all_hi      = np.concatenate(all_hi)
    all_covered = np.concatenate(all_covered)  # (N_total,)

    return {
        "lo":       all_lo,
        "hi":       all_hi,
        "covered":  all_covered,
        "metrics": {
            "joint_coverage": all_covered.mean(),        # all horizons jointly inside
            "width":          (all_hi - all_lo).mean(),
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading data ...")
    wide = load_hosp_wide()
    train_wide, cal_wide, test_wide = split_wide(wide)

    print(f"\nLoading Chronos model: {MODEL_ID} ...")
    pipeline = BaseChronosPipeline.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.float32,
    )

    print("\n--- Conformal PID (Angelopoulos et al. 2023) ---")
    print(f"{'Alpha':>6}  {'Nominal':>8}  {'Coverage':>10}  {'Width':>10}")
    print("-" * 40)

    for alpha in ALPHAS:
        result = run_pid(pipeline, wide, train_wide, cal_wide, test_wide, alpha)
        m = result["metrics"]
        print(
            f"{alpha:>6.2f}  {1-alpha:>8.0%}  "
            f"{m['joint_coverage']:>10.3f}  "
            f"{m['width']:>10.2f}"
        )


if __name__ == "__main__":
    main()
