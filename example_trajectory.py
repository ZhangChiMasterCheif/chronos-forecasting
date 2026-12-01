"""
Print ONE real example 14-day forecast trajectory from the cached results, for
naive vs cqr_joint (and cqr_perstep), to report in the paper.

By default it selects the clearest illustrative window: one where the NAIVE
interval misses JOINTLY (>=1 day falls outside) but CQR-JOINT covers all 14 days
-- i.e. exactly the failure joint coverage is about, and the fix. It prints a
per-day table (date, truth, each method's band, covered?) and, if matplotlib is
available, saves a paper-ready figure.

Run AFTER native_conformal_eval.py (needs cache/native_{model}_{cal,test}.npz).

Usage
-----
    python example_trajectory.py                              # chronos_2, alpha=0.10
    python example_trajectory.py --model chronos_bolt_small --alpha 0.20
    python example_trajectory.py --pick 3                     # choose a different candidate
    python example_trajectory.py --no-plot
"""
import argparse
import os

import numpy as np

from covid_dataset import load_hosp_wide, split_wide
from native_quantile_eval import CONTEXT_LEN, PRED_LEN, STRIDE, CACHE_DIR
from native_conformal_eval import base_at, cqr_joint, cqr_perstep


def window_metadata(test_wide):
    """(state, origin_date) per pooled window, in the SAME order the cubes were
    built (make_windows_with_state: states in column order, sliding stride)."""
    meta = []
    for state in test_wide.columns:
        series = test_wide[state].values
        T = len(series)
        starts = range(0, T - CONTEXT_LEN - PRED_LEN + 1, STRIDE)
        if len(list(starts)) == 0:
            continue
        for start in range(0, T - CONTEXT_LEN - PRED_LEN + 1, STRIDE):
            meta.append((state, test_wide.index[start + CONTEXT_LEN]))
    return meta


def load_cube(model, split):
    d = np.load(os.path.join(CACHE_DIR, f"native_{model}_{split}.npz"))
    return d["quantiles"], d["futures"]


def covered_mask(lo, hi, y):
    return (y >= lo) & (y <= hi)


def main(model, alpha, pick, want_plot):
    cal_cube, cal_fut = load_cube(model, "cal")
    test_cube, test_fut = load_cube(model, "test")

    cal_base = base_at(cal_cube, alpha)
    test_base = base_at(test_cube, alpha)
    if cal_base is None or test_base is None:
        raise SystemExit(f"{model} has no native band at alpha={alpha} "
                         f"(tail quantiles out of trained range). Try a larger alpha.")

    naive_lo, naive_hi = test_base
    cj_lo, cj_hi = cqr_joint(cal_base[0], cal_base[1], cal_fut, test_base[0], test_base[1], alpha)
    cp_lo, cp_hi = cqr_perstep(cal_base[0], cal_base[1], cal_fut, test_base[0], test_base[1], alpha)

    y = np.asarray(test_fut, float)
    valid = ~np.isnan(y)
    full_valid = valid.all(axis=1)

    naive_in = covered_mask(naive_lo, naive_hi, y)
    cj_in = covered_mask(cj_lo, cj_hi, y)

    naive_joint = (naive_in | ~valid).all(axis=1)
    cj_joint = (cj_in | ~valid).all(axis=1)

    # illustrative candidates: fully-observed windows, naive misses jointly,
    # cqr_joint covers jointly. Rank by fewest naive-missed days (cleanest figure).
    n_naive_miss = (~naive_in & valid).sum(axis=1)
    cand = np.where(full_valid & ~naive_joint & cj_joint)[0]
    if cand.size:
        cand = cand[np.argsort(n_naive_miss[cand])]
        note = "naive misses jointly; cqr_joint covers all 14 days"
    else:
        # fallback: largest coverage improvement among fully-observed windows
        improvement = (cj_in.sum(1) - naive_in.sum(1))
        cand = np.where(full_valid)[0]
        cand = cand[np.argsort(-improvement[cand])]
        note = "(no clean naive-miss / cqr-cover window; showing largest improvement)"

    if cand.size == 0:
        raise SystemExit("No fully-observed windows found.")
    idx = int(cand[min(pick, len(cand) - 1)])

    # metadata (state, origin date)
    meta = window_metadata(split_wide(load_hosp_wide())[2])
    state, origin = meta[idx] if len(meta) == len(y) else ("?", None)
    import pandas as pd
    dates = pd.date_range(origin, periods=PRED_LEN, freq="D") if origin is not None else range(PRED_LEN)

    # ---- print ----
    print(f"\nExample: {model}, alpha={alpha} ({1-alpha:.0%} nominal)")
    print(f"State: {state}   forecast origin: {origin.date() if origin is not None else '?'}   "
          f"candidate {pick+1}/{len(cand)}")
    print(f"Selection: {note}\n")
    print(f"{'day':>3} {'date':>11} {'truth':>8} | "
          f"{'naive_lo':>9} {'naive_hi':>9} {'in':>3} | "
          f"{'cqrJ_lo':>9} {'cqrJ_hi':>9} {'in':>3} | "
          f"{'cqrPS_lo':>9} {'cqrPS_hi':>9} {'in':>3}")
    for h in range(PRED_LEN):
        d = dates[h].date() if origin is not None else h + 1
        ni = "yes" if naive_in[idx, h] else "NO"
        ci = "yes" if cj_in[idx, h] else "NO"
        pi = "yes" if (cp_lo[idx, h] <= y[idx, h] <= cp_hi[idx, h]) else "NO"
        print(f"{h+1:>3} {str(d):>11} {y[idx,h]:>8.1f} | "
              f"{naive_lo[idx,h]:>9.1f} {naive_hi[idx,h]:>9.1f} {ni:>3} | "
              f"{cj_lo[idx,h]:>9.1f} {cj_hi[idx,h]:>9.1f} {ci:>3} | "
              f"{cp_lo[idx,h]:>9.1f} {cp_hi[idx,h]:>9.1f} {pi:>3}")

    def summ(name, lo, hi, inmask):
        cov = int((inmask[idx] & valid[idx]).sum())
        nv = int(valid[idx].sum())
        jt = "COVERED" if (inmask[idx] | ~valid[idx]).all() else "MISS"
        w = float((hi[idx] - lo[idx])[valid[idx]].mean())
        print(f"  {name:<12} days covered {cov}/{nv}   joint: {jt:<8} mean width {w:.1f}")
    print()
    summ("naive", naive_lo, naive_hi, naive_in)
    summ("cqr_joint", cj_lo, cj_hi, cj_in)
    summ("cqr_perstep", cp_lo, cp_hi, covered_mask(cp_lo, cp_hi, y))

    # ---- optional figure ----
    if want_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            x = np.arange(1, PRED_LEN + 1)
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
            for ax, (name, lo, hi, inm) in zip(
                axes,
                [("Naive (native quantiles)", naive_lo, naive_hi, naive_in),
                 ("CQR-joint", cj_lo, cj_hi, cj_in)],
            ):
                ax.fill_between(x, lo[idx], hi[idx], alpha=0.30, color="steelblue",
                                label="prediction interval")
                ax.plot(x, y[idx], "-o", color="black", ms=4, label="truth")
                miss = ~inm[idx] & valid[idx]
                if miss.any():
                    ax.plot(x[miss], y[idx][miss], "x", color="crimson", ms=10,
                            mew=2, label="outside interval")
                jt = "all 14 covered" if (inm[idx] | ~valid[idx]).all() else "joint MISS"
                ax.set_title(f"{name}  ({jt})")
                ax.set_xlabel("horizon (days ahead)")
                ax.legend(fontsize=8)
            axes[0].set_ylabel("COVID admissions")
            fig.suptitle(f"{model} — {state}, origin {origin.date() if origin is not None else '?'}, "
                         f"{1-alpha:.0%} nominal")
            fig.tight_layout()
            out = f"example_{model}_a{int(alpha*100):02d}"
            fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=150)
            plt.close(fig)
            print(f"\nSaved {out}.pdf / .png")
        except Exception as e:
            print(f"\n(plot skipped: {e})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="chronos_2")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--pick", type=int, default=0, help="which candidate window (0=cleanest)")
    p.add_argument("--no-plot", dest="plot", action="store_false")
    args = p.parse_args()
    main(args.model, args.alpha, args.pick, args.plot)
