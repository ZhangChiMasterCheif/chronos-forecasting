"""
COVID hospitalization dataset loader for Chronos conformal prediction.

Data source: data_ghobadk1/chi/Covid/covid_data/timeseries/hosp_daily_state.csv
Structure:   wide-format CSV, one row per (state, date)
             columns: state, fips, date, "Confirmed COVID-19 Hospital Admissions"
             values are daily new admissions (not cumulative)

Splits (time-based, never random for time series):
  train:       2020-07-01  to  2021-12-31   (for finetuning)
  calibration: 2022-01-01  to  2022-06-30   (for fitting conformal scores)
  test:        2022-07-01  to  end           (for evaluating coverage)
"""

import numpy as np
import pandas as pd
import torch
from typing import List, Tuple

HOSP_CSV = "../Covid/covid_data/timeseries/hosp_daily_state.csv"
HOSP_COL = "Confirmed COVID-19 Hospital Admissions"

TRAIN_END  = "2021-12-31"
CAL_START  = "2022-01-01"
CAL_END    = "2022-06-30"
TEST_START = "2022-07-01"


# ---------------------------------------------------------------------------
# Shared experiment parameters (updates.md)
#
# These live here because covid_dataset is the one module every method script
# already imports. Per-file ALPHAS/NUM_SAMPLES are updated to match.
# ---------------------------------------------------------------------------

# §4: full miscoverage grid. 0.50 gives the forecast hub's 50% interval.
ALPHAS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]

# §2/§3: draw and cache 200 sample paths; the sample-count sweep (Chronos-T5
# only) subsamples K from this 200-sample cache.
NUM_SAMPLES = 200
K_SWEEP = [16, 32, 64, 100, 200]

# §2: forecast-hub quantile grid (23 levels), for saving native quantiles.
# 0.01, 0.025, 0.05, 0.10, 0.15, ..., 0.90, 0.95, 0.975, 0.99
HUB_QUANTILES = (
    [0.01, 0.025, 0.05]
    + [round(0.05 * i, 2) for i in range(2, 19)]   # 0.10, 0.15, ..., 0.90
    + [0.95, 0.975, 0.99]
)

# §4.1: quantile-tracker (P-term only) learning rates. 0.1 is the main table;
# {0.01, 0.5} go in the appendix sweep. B_hat uses a trailing window of w=8.
PID_LR = 0.1
PID_TRAIL_W = 8
LR_SWEEP = [0.1, 0.01, 0.5]

# §4.2: ACI step sizes. 0.005 is the main setting; {0.01, 0.05} the appendix.
ACI_GAMMA = 0.005
GAMMA_SWEEP = [0.005, 0.01, 0.05]

# §1.4: calibration conditions. `rolling` recalibrates each test origin on the
# most recent ROLLING_WEEKS weeks of windows whose horizon ends before it.
CALIB_MODES = ("static", "rolling")
ROLLING_WEEKS = 26


def load_hosp_wide() -> pd.DataFrame:
    """
    Load hosp_daily_state.csv and return a wide DataFrame:
      - rows:    dates (DatetimeIndex, daily frequency)
      - columns: state abbreviations (50 states), derived from 'state' column
      - values:  daily new hospital admissions (float, NaN where missing)

    The CSV has one row per (state, date) with a single target column.
    We pivot so each state becomes its own column, then reindex to a full
    daily calendar so date gaps become NaN (Chronos handles NaN natively).
    """
    df = pd.read_csv(HOSP_CSV, parse_dates=["date"])

    # use state abbreviation from 'fips' would work too, but 'state' is cleaner
    # the CSV 'state' column holds full state names; derive abbreviation from fips
    # actually the CSV has 'state' as full name — pivot on that, rename later if needed
    wide = df.pivot_table(index="date", columns="state", values=HOSP_COL, aggfunc="first")
    wide = wide.sort_index()

    full_dates = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    wide = wide.reindex(full_dates)

    return wide


def split_wide(wide: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split wide DataFrame into train / calibration / test by date.
    Returns three DataFrames with the same columns (states).
    """
    train = wide.loc[:TRAIN_END]
    cal   = wide.loc[CAL_START:CAL_END]
    test  = wide.loc[TEST_START:]
    return train, cal, test


def to_tensor_list(df: pd.DataFrame) -> List[torch.Tensor]:
    """
    Convert a wide DataFrame to a list of 1D float32 tensors, one per state.
    NaN values are preserved (Chronos treats them as missing observations).
    """
    tensors = []
    for state in df.columns:
        arr = df[state].values.astype(np.float32)
        tensors.append(torch.tensor(arr))
    return tensors


def make_windows(
    series: torch.Tensor,
    context_len: int,
    pred_len: int,
    stride: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Slide a window over a single time series and return all (context, future) pairs.

    Parameters
    ----------
    series      : 1D tensor of length T
    context_len : number of past steps fed to Chronos as input
    pred_len    : number of future steps to predict / evaluate
    stride      : step between window starts (use > 1 to reduce overlap)

    Returns
    -------
    contexts : (N, context_len)  — input windows
    futures  : (N, pred_len)     — ground truth future windows
    """
    T = len(series)
    starts = range(0, T - context_len - pred_len + 1, stride)
    contexts = torch.stack([series[i : i + context_len] for i in starts])
    futures  = torch.stack([series[i + context_len : i + context_len + pred_len] for i in starts])
    return contexts, futures


def make_all_windows(
    tensor_list: List[torch.Tensor],
    context_len: int,
    pred_len: int,
    stride: int = 7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply make_windows to every state and concatenate across states.

    Returns
    -------
    contexts : (N_total, context_len)
    futures  : (N_total, pred_len)
    """
    all_ctx, all_fut = [], []
    for series in tensor_list:
        ctx, fut = make_windows(series, context_len, pred_len, stride)
        all_ctx.append(ctx)
        all_fut.append(fut)
    return torch.cat(all_ctx), torch.cat(all_fut)


def rolling_cal_indices(cal_end_dates, origin_date, weeks: int = ROLLING_WEEKS) -> np.ndarray:
    """
    §1.4 rolling calibration: indices of calibration windows eligible to
    calibrate a test forecast made at `origin_date`.

    A window is eligible if its whole horizon ends strictly before the origin
    (no target leaks past the forecast time) and within the most recent `weeks`
    weeks. This removes the dependence on the fixed Omicron-peak calibration
    period used by the `static` condition.

    Parameters
    ----------
    cal_end_dates : array-like of the last target date of each calibration window
    origin_date   : forecast origin (first predicted date) of the test window
    weeks         : trailing window length W (default ROLLING_WEEKS = 26)

    Returns
    -------
    np.ndarray of integer indices into `cal_end_dates`.
    """
    end = pd.to_datetime(np.asarray(cal_end_dates))
    origin = pd.Timestamp(origin_date)
    cutoff = origin - pd.Timedelta(weeks=weeks)
    mask = (end < origin) & (end >= cutoff)
    return np.where(mask)[0]


if __name__ == "__main__":
    wide = load_hosp_wide()
    print(f"Wide DataFrame: {wide.shape}  (dates x states)")
    print(f"Date range:     {wide.index[0].date()} → {wide.index[-1].date()}")
    print(f"States:         {list(wide.columns)[:5]} ...")
    print(f"NaN fraction:   {wide.isna().mean().mean():.3f}")

    train, cal, test = split_wide(wide)
    print(f"\nTrain:  {train.index[0].date()} → {train.index[-1].date()}  ({len(train)} days)")
    print(f"Cal:    {cal.index[0].date()} → {cal.index[-1].date()}  ({len(cal)} days)")
    print(f"Test:   {test.index[0].date()} → {test.index[-1].date()}  ({len(test)} days)")

    cal_tensors = to_tensor_list(cal)
    print(f"\nCal tensor list: {len(cal_tensors)} states, each length {cal_tensors[0].shape[0]}")

    CONTEXT_LEN = 60
    PRED_LEN    = 14
    ctx, fut = make_all_windows(cal_tensors, CONTEXT_LEN, PRED_LEN, stride=7)
    print(f"\nCalibration windows:  contexts {tuple(ctx.shape)}, futures {tuple(fut.shape)}")
