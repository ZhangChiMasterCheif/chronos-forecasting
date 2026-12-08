"""
Visual explainer: every method vs. the ground-truth trajectory, overall and per state.

Built for learning / showing an advisor what "naive vs conformal" and
"per-step vs joint coverage" actually look like on the COVID data.

Figures written to --outdir (default viz/):

  1_one_window_<model>_a<NN>.png
        ONE 14-day forecast, all methods side by side, truth overlaid, days that
        fall outside the band marked with a red x. Picks a window where naive
        misses jointly but CQR-joint covers all 14 days. Best single slide for
        explaining joint coverage.

  2_timeline_<state>_<model>_a<NN>.png        (for --states, default 4 big states)
        Whole test period for one state. One row per method; truth = black line;
        each 14-day forecast drawn as a shaded band (non-overlapping windows so
        bands tile); misses in red. Row titles give that state's per-step and
        joint coverage and mean width.

  3_coverage_by_state_<model>_a<NN>.png
        Every state on one plot: per-step coverage (left) and joint coverage
        (right) for each method, with the nominal line. Shows at a glance that
        naive is fine per-step but collapses jointly in essentially every state,
        and that CQR-joint / tracker lift it.

  4_all_states_<model>_a<NN>.pdf
        Multi-page PDF, one page per state, same layout as figure 2.

  per_state_coverage_<model>_a<NN>.csv
        The numbers behind figure 3.

Methods: naive (model's own quantiles), cqr_joint, cqr_perstep, tracker (§4.1).
Uses the caches written by native_conformal_eval.py -- run that first.
No model inference here, so it is fast and light on memory.

Usage
-----
    python visualize_methods.py                                   # chronos_2, 90%
    python visualize_methods.py --alpha 0.20
    python visualize_methods.py --model chronos_bolt_small --alpha 0.20
    python visualize_methods.py --states Maryland "New York" --no-pdf
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages

from covid_dataset import load_hosp_wide, split_wide
from native_quantile_eval import CONTEXT_LEN, PRED_LEN, STRIDE, CACHE_DIR
from native_conformal_eval import base_at, cqr_joint, cqr_perstep, tracker, MED_IDX

METHOD_ORDER = ["naive", "cqr_joint", "cqr_perstep", "tracker"]
COLORS = {"naive": "#7f7f7f", "cqr_joint": "#1f77b4",
          "cqr_perstep": "#2ca02c", "tracker": "#9467bd"}
LABELS = {"naive": "Naive (model's own quantiles)",
          "cqr_joint": "CQR-joint (conformal, targets all 14 days)",
          "cqr_perstep": "CQR-per-step (conformal, targets each day)",
          "tracker": "Online tracker (conformal, adapts over time)"}
DEFAULT_STATES = ["California", "Texas", "Florida", "New York"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_cache(model, split):
    path = os.path.join(CACHE_DIR, f"native_{model}_{split}.npz")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path} -- run native_conformal_eval.py first")
    d = np.load(path)
    if "state_idx" not in d.files:
        raise SystemExit(f"{path} has no state labels -- rerun native_conformal_eval.py")
    return d["quantiles"], d["futures"].astype(float), d["state_idx"]


def window_metadata(test_wide):
    """(state, origin_date, j) per window, same order the caches were built in."""
    rows = []
    T = len(test_wide)
    for state in test_wide.columns:
        for j, start in enumerate(range(0, T - CONTEXT_LEN - PRED_LEN + 1, STRIDE)):
            rows.append((state, test_wide.index[start + CONTEXT_LEN], j))
    return rows


def build_intervals(model, alpha):
    cal_cube, cal_fut, cal_state = load_cache(model, "cal")
    test_cube, test_fut, test_state = load_cache(model, "test")

    out = {}
    cb, tb = base_at(cal_cube, alpha), base_at(test_cube, alpha)
    if cb is not None and tb is not None:
        out["naive"] = tb
        out["cqr_joint"] = cqr_joint(cb[0], cb[1], cal_fut, tb[0], tb[1], alpha)
        out["cqr_perstep"] = cqr_perstep(cb[0], cb[1], cal_fut, tb[0], tb[1], alpha)
    else:
        print(f"  note: {model} has no native quantiles at alpha={alpha}; "
              f"only the tracker (median-based) is shown")
    out["tracker"] = tracker(cal_cube[:, :, MED_IDX], cal_fut, cal_state,
                             test_cube[:, :, MED_IDX], test_fut, test_state, alpha)
    out = {m: (np.asarray(lo, float), np.asarray(hi, float)) for m, (lo, hi) in out.items()}
    return out, test_fut


def stats(lo, hi, y, idx):
    """per-step coverage, joint coverage, mean width over windows `idx`."""
    yy, l, h = y[idx], lo[idx], hi[idx]
    v = ~np.isnan(yy)
    inn = (yy >= l) & (yy <= h)
    per = inn[v].mean() if v.any() else np.nan
    js = [inn[i][v[i]].all() for i in range(len(yy)) if v[i].any()]
    joint = float(np.mean(js)) if js else np.nan
    width = (h - l)[v].mean() if v.any() else np.nan
    return float(per), joint, float(width)


# ---------------------------------------------------------------------------
# Figure 1: one window, all methods
# ---------------------------------------------------------------------------

def pick_window(intervals, y):
    v = ~np.isnan(y)
    full = v.all(axis=1)
    if "naive" in intervals:
        nlo, nhi = intervals["naive"]
        clo, chi = intervals["cqr_joint"]
        n_in = (y >= nlo) & (y <= nhi)
        c_in = (y >= clo) & (y <= chi)
        cand = np.where(full & ~n_in.all(1) & c_in.all(1))[0]
        if cand.size:
            # fewest naive misses = cleanest picture ("one day escapes")
            return int(cand[np.argmin((~n_in[cand]).sum(1))])
    cand = np.where(full)[0]
    return int(cand[np.argmax(np.nanstd(y[cand], axis=1))])


def fig_one_window(intervals, y, meta, idx, model, alpha, outdir):
    methods = [m for m in METHOD_ORDER if m in intervals]
    state, origin, _ = meta[idx]
    x = np.arange(1, PRED_LEN + 1)
    fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        lo, hi = intervals[m]
        inn = (y[idx] >= lo[idx]) & (y[idx] <= hi[idx])
        ax.fill_between(x, lo[idx], hi[idx], color=COLORS[m], alpha=0.30, label="interval")
        ax.plot(x, y[idx], "-o", color="black", ms=4, lw=1.4, label="ground truth")
        if (~inn).any():
            ax.plot(x[~inn], y[idx][~inn], "x", color="crimson", ms=11, mew=2.5,
                    label="outside interval")
        k = int(inn.sum())
        joint = "✓ all 14 inside" if k == PRED_LEN else "✗ joint MISS"
        ax.set_title(f"{LABELS[m]}\n{k}/{PRED_LEN} days inside · {joint}\n"
                     f"mean width {float((hi[idx]-lo[idx]).mean()):.0f}", fontsize=9)
        ax.set_xlabel("days ahead")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("daily COVID admissions")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"One 14-day forecast — {state}, issued {origin.date()} — "
                 f"{model}, {1-alpha:.0%} nominal", fontsize=11)
    fig.text(0.5, -0.02,
             "Per-step coverage counts each day separately (13/14 looks fine). "
             "Joint coverage asks whether ALL 14 days are inside — one escaping day makes the whole forecast a miss.",
             ha="center", fontsize=9, style="italic")
    fig.tight_layout()
    out = os.path.join(outdir, f"1_one_window_{model}_a{int(round(alpha*100)):02d}.png")
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Figure 2/4: per-state timeline
# ---------------------------------------------------------------------------

def draw_state(fig, state, intervals, y, meta, test_wide, model, alpha):
    methods = [m for m in METHOD_ORDER if m in intervals]
    idx_all = np.array([i for i, (s, _, _) in enumerate(meta) if s == state])
    if idx_all.size == 0:
        return False
    # non-overlapping windows so the bands tile instead of stacking
    step = max(PRED_LEN // STRIDE, 1)
    idx_tile = np.array([i for i in idx_all if meta[i][2] % step == 0])

    first = meta[idx_all[0]][1]
    last = meta[idx_all[-1]][1] + pd.Timedelta(days=PRED_LEN - 1)
    truth = test_wide[state].loc[first:last]

    axes = fig.subplots(len(methods), 1, sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        lo, hi = intervals[m]
        ax.plot(truth.index, truth.values, color="black", lw=1.0, label="ground truth", zorder=3)
        for i in idx_tile:
            dates = pd.date_range(meta[i][1], periods=PRED_LEN, freq="D")
            ax.fill_between(dates, lo[i], hi[i], color=COLORS[m], alpha=0.35, lw=0)
            inn = (y[i] >= lo[i]) & (y[i] <= hi[i])
            miss = ~inn & ~np.isnan(y[i])
            if miss.any():
                ax.plot(dates[miss], y[i][miss], "x", color="crimson", ms=5, mew=1.5, zorder=4)
        per, joint, width = stats(lo, hi, y, idx_all)
        ax.set_title(f"{LABELS[m]} — per-step {per:.2f} · joint {joint:.2f} · width {width:.0f}",
                     fontsize=9, loc="left")
        ax.grid(alpha=0.25)
        ax.set_ylabel("admissions", fontsize=8)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    fig.suptitle(f"{state} — test period, {model}, {1-alpha:.0%} nominal  "
                 f"(red x = day outside its interval; coverage over all windows, bands show every 2nd)",
                 fontsize=10)
    return True


def fig_state(state, intervals, y, meta, test_wide, model, alpha, outdir):
    n = len([m for m in METHOD_ORDER if m in intervals])
    fig = plt.figure(figsize=(13, 2.6 * n + 0.8), layout="constrained")
    if not draw_state(fig, state, intervals, y, meta, test_wide, model, alpha):
        print(f"  skip {state}: not in data")
        plt.close(fig)
        return
    out = os.path.join(outdir, f"2_timeline_{state.replace(' ', '_')}_{model}_a{int(round(alpha*100)):02d}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


def pdf_all_states(intervals, y, meta, test_wide, model, alpha, outdir):
    n = len([m for m in METHOD_ORDER if m in intervals])
    out = os.path.join(outdir, f"4_all_states_{model}_a{int(round(alpha*100)):02d}.pdf")
    with PdfPages(out) as pdf:
        for state in test_wide.columns:
            fig = plt.figure(figsize=(13, 2.6 * n + 0.8), layout="constrained")
            if draw_state(fig, state, intervals, y, meta, test_wide, model, alpha):
                pdf.savefig(fig)
            plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Figure 3: coverage by state
# ---------------------------------------------------------------------------

def fig_coverage_by_state(intervals, y, meta, model, alpha, outdir):
    methods = [m for m in METHOD_ORDER if m in intervals]
    states = list(dict.fromkeys(s for s, _, _ in meta))
    rows = []
    for s in states:
        idx = np.array([i for i, (st, _, _) in enumerate(meta) if st == s])
        for m in methods:
            per, joint, width = stats(*intervals[m], y, idx)
            rows.append(dict(state=s, method=m, per_step=per, joint=joint, width=width))
    df = pd.DataFrame(rows)
    csv = os.path.join(outdir, f"per_state_coverage_{model}_a{int(round(alpha*100)):02d}.csv")
    df.to_csv(csv, index=False)
    print(f"  wrote {csv}")

    key = "naive" if "naive" in methods else methods[0]
    order = (df[df.method == key].sort_values("joint")["state"].tolist())
    ypos = {s: i for i, s in enumerate(order)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 0.22 * len(order) + 2), sharey=True)
    for ax, col, title in [(axes[0], "per_step", "Per-step coverage (each day separately)"),
                           (axes[1], "joint", "Joint coverage (all 14 days at once)")]:
        for m in methods:
            sub = df[df.method == m]
            ax.scatter(sub[col], [ypos[s] for s in sub.state], s=18,
                       color=COLORS[m], label=LABELS[m], alpha=0.85)
        ax.axvline(1 - alpha, color="crimson", ls="--", lw=1.2, label=f"nominal {1-alpha:.0%}")
        ax.set_xlim(-0.02, 1.02)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order, fontsize=7)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Coverage in each state — {model}, {1-alpha:.0%} nominal "
                 f"(states sorted by {key} joint coverage)", fontsize=11)
    fig.tight_layout()
    out = os.path.join(outdir, f"3_coverage_by_state_{model}_a{int(round(alpha*100)):02d}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------

def main(model, alpha, states, outdir, want_pdf):
    os.makedirs(outdir, exist_ok=True)
    test_wide = split_wide(load_hosp_wide())[2]
    meta = window_metadata(test_wide)

    intervals, y = build_intervals(model, alpha)
    if len(meta) != len(y):
        raise SystemExit(f"window count mismatch ({len(meta)} vs {len(y)}); "
                         f"rerun native_conformal_eval.py with the current settings")

    print(f"\n{model}, alpha={alpha}: methods = {list(intervals)}")
    print("Overall:")
    for m in intervals:
        per, joint, width = stats(*intervals[m], y, np.arange(len(y)))
        print(f"  {m:<12} per-step {per:.3f}  joint {joint:.3f}  width {width:.1f}")

    fig_one_window(intervals, y, meta, pick_window(intervals, y), model, alpha, outdir)
    for s in states:
        fig_state(s, intervals, y, meta, test_wide, model, alpha, outdir)
    fig_coverage_by_state(intervals, y, meta, model, alpha, outdir)
    if want_pdf:
        pdf_all_states(intervals, y, meta, test_wide, model, alpha, outdir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="chronos_2",
                   choices=["chronos_2", "chronos_bolt_small"])
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--states", nargs="+", default=DEFAULT_STATES)
    p.add_argument("--outdir", default="viz")
    p.add_argument("--no-pdf", dest="pdf", action="store_false")
    a = p.parse_args()
    main(a.model, a.alpha, a.states, a.outdir, a.pdf)
