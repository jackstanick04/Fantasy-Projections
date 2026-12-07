"""
Metrics, per-group breakdowns and paired bootstrap confidence intervals.

Conventions (same as baseline.py):
    RMSE / MAE are in PPR points per game.
    bias = mean(pred - actual), so positive means the model overpredicts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(y_true, y_pred) -> dict:
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return {
        "n":    len(err),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae":  float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
    }


def rmse(y_true, y_pred) -> float:
    return metrics(y_true, y_pred)["rmse"]


def metrics_by_group(df: pd.DataFrame, pred_cols: dict[str, str], y_col: str,
                     group_col: str | None = None) -> pd.DataFrame:
    """One row per (model, group). pred_cols maps model name -> prediction column."""
    groups = [(None, df)] if group_col is None else df.groupby(group_col, observed=True)
    rows = []
    for g, sub in groups:
        for model, col in pred_cols.items():
            row = {"model": model}
            if group_col is not None:
                row[group_col] = g
            row.update(metrics(sub[y_col], sub[col]))
            rows.append(row)
    return pd.DataFrame(rows)


def paired_bootstrap(y_true, preds: dict[str, np.ndarray], reference: str,
                     n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """
    Paired bootstrap over test rows. Every model is scored on the *same*
    resampled rows in each replicate, so the CI on the RMSE difference
    accounts for the fact that models make correlated errors.

    Returns per model: RMSE with a 95% percentile CI, the RMSE difference vs.
    `reference` (model - reference; negative = model is better) with a 95% CI,
    and the share of replicates in which the model beats the reference.
    """
    y = np.asarray(y_true, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))

    sq_err = {m: (np.asarray(p, dtype=float) - y) ** 2 for m, p in preds.items()}
    ref_boot = np.sqrt(sq_err[reference][idx].mean(axis=1))
    ref_point = np.sqrt(sq_err[reference].mean())

    rows = []
    for m, se in sq_err.items():
        boot = np.sqrt(se[idx].mean(axis=1))
        diff = boot - ref_boot
        point = np.sqrt(se.mean())
        d_lo, d_hi = np.percentile(diff, [2.5, 97.5])
        rows.append({
            "model":         m,
            "reference":     reference,
            "n":             len(y),
            "rmse":          point,
            "rmse_ci_lo":    np.percentile(boot, 2.5),
            "rmse_ci_hi":    np.percentile(boot, 97.5),
            "diff_vs_ref":   point - ref_point,
            "diff_ci_lo":    d_lo,
            "diff_ci_hi":    d_hi,
            "p_beats_ref":   float(np.mean(diff < 0)),
            # CI excludes zero -> the difference is distinguishable from zero
            "significant":   bool(m != reference and (d_hi < 0 or d_lo > 0)),
        })
    return pd.DataFrame(rows)
