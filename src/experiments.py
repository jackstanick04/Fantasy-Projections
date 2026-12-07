"""
Main comparison, ablations, robustness checks and error analysis.

Reuses the existing pipeline: model_table.csv (build_data.py) for features,
target and the primary split, and baseline.py for the two baselines.
Run everything with `python run_experiments.py` from the repo root.

Test-set discipline: every hyperparameter and every "best model" choice below
is made on validation RMSE. Test numbers are only computed for the resulting
configurations, never used to choose between them.

Outputs:
    results/tables/*.csv          all tables
    results/latex/*.tex           booktabs versions of the main and ablation tables
    results/predictions/*.csv     row-level predictions (used by figures.py)
    results/run_info.json         selected models, hyperparameters, library versions
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

import baseline
import build_data
from evaluation import metrics, metrics_by_group, paired_bootstrap
from models import (FEATURE_SETS, LINEAR_MODELS, MODEL_SPECS, SEED, TREE_MODELS,
                    design_matrix, tune_on_val, variant_name)

ROOT    = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
TABLES, LATEX, PREDS = RESULTS / "tables", RESULTS / "latex", RESULTS / "predictions"

Y = build_data.Y_COL
BASELINES = {"last_season": baseline.predict_last_season,
             "three_year_avg": baseline.predict_three_year_avg}
REFERENCE = "three_year_avg"     # strongest baseline; all deltas are vs. this
N_BOOT = 2000
SPLIT_SEEDS = list(range(10))    # seed 0 is the primary split
TEMPORAL = {"train": (2006, 2019), "val": (2020, 2021), "test": (2022, 2024)}

PRIOR_TIER_BINS   = [0, 6, 10, 14, 18, np.inf]
PRIOR_TIER_LABELS = ["<6", "6-10", "10-14", "14-18", "18+"]
CHANGE_BINS   = [-np.inf, -5, -2, 2, 5, np.inf]
CHANGE_LABELS = ["drop >5", "drop 2-5", "within 2", "rise 2-5", "rise >5"]

DISPLAY = {
    "last_season": "Last season", "three_year_avg": "3-yr average",
    "linreg": "Linear regression", "ridge": "Ridge",
    "hgb": "Gradient boosting", "rf": "Random forest",
}


def display_name(variant: str) -> str:
    base, _, pos = variant.partition("+")
    return DISPLAY[base] + (" + position" if pos else "")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_player_names() -> dict:
    names = {}
    for path in sorted(RAW_DIR.glob("player_stats_season_*.csv")):
        raw = pd.read_csv(path, usecols=["player_id", "player_display_name"])
        names.update(zip(raw["player_id"], raw["player_display_name"]))
    return names


def load_data() -> pd.DataFrame:
    """model_table.csv + baseline lags/predictions + a few columns for error analysis."""
    df = baseline.load_model_table(baseline.MODEL_TABLE,
                                   baseline.build_lag_history(baseline.STATS_ALL))
    stats = pd.read_csv(baseline.STATS_ALL, usecols=["player_id", "season", "games"])
    prev = stats.assign(season=stats["season"] + 1).rename(columns={"games": "games_prev"})
    df = df.merge(prev, on=["player_id", "season"], how="left")

    df["player_name"] = df["player_id"].map(load_player_names())
    df["prior_ppg"] = df["fp_lag1"]
    df["prior_tier"] = pd.cut(df["prior_ppg"], PRIOR_TIER_BINS, labels=PRIOR_TIER_LABELS, right=False)
    df["actual_change"] = pd.cut(df[Y] - df["prior_ppg"], CHANGE_BINS, labels=CHANGE_LABELS)
    for name, fn in BASELINES.items():
        df[f"pred_{name}"] = fn(df)

    assert len(df) == 2217 and df["games_prev"].notna().all() and df["fp_lag1"].notna().all()
    return df


def temporal_split(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for name, (lo, hi) in TEMPORAL.items():
        out.loc[out["season"].between(lo, hi), "split"] = name
    return out


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------

def run_comparison(df: pd.DataFrame, feature_set: str = "all",
                   models=tuple(MODEL_SPECS), positions=(False, True)):
    """Tune each (model, with/without position) on val, predict val + test.
    Returns (val/test rows with pred_<variant> columns, fitted models, params, tuning log)."""
    feats = FEATURE_SETS[feature_set]
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    ev = df[df["split"].isin(["val", "test"])].copy()
    fitted, params, log = {}, {}, []
    for model in models:
        for use_pos in positions:
            v = variant_name(model, use_pos)
            est, best_params, _, tlog = tune_on_val(
                model, design_matrix(train, feats, use_pos), train[Y],
                design_matrix(val, feats, use_pos), val[Y])
            ev[f"pred_{v}"] = est.predict(design_matrix(ev, feats, use_pos))
            fitted[v], params[v] = est, best_params
            log += [{"variant": v, "feature_set": feature_set, **t} for t in tlog]
    return ev, fitted, params, log


def summary_table(ev: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    rows = []
    for v in variants:
        row = {"model": v, "display": display_name(v)}
        for split in ["val", "test"]:
            sub = ev[ev["split"] == split]
            for k, val in metrics(sub[Y], sub[f"pred_{v}"]).items():
                row[f"{split}_{k}"] = val
        rows.append(row)
    return pd.DataFrame(rows)


def pick_best(summary: pd.DataFrame, family: tuple[str, ...]) -> str:
    """Lowest *validation* RMSE among variants of the given model family."""
    sub = summary[summary["model"].str.split("+").str[0].isin(family)]
    return sub.sort_values("val_rmse").iloc[0]["model"]


def bootstrap_test(ev: pd.DataFrame, variants: list[str], reference: str) -> pd.DataFrame:
    test = ev[ev["split"] == "test"]
    return paired_bootstrap(test[Y].values, {v: test[f"pred_{v}"].values for v in variants},
                            reference=reference, n_boot=N_BOOT, seed=SEED)


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------

def ablations(df: pd.DataFrame, chosen: list[str]) -> pd.DataFrame:
    """Retrain + retune the chosen models on each feature set (position setting held fixed)."""
    out = []
    for v in chosen:
        model, use_pos = v.split("+")[0], v.endswith("+pos")
        ev_all = None
        rows, test_preds = [], {}
        for fs, feats in FEATURE_SETS.items():
            ev, _, params, _ = run_comparison(df, fs, models=(model,), positions=(use_pos,))
            s = summary_table(ev, [v]).iloc[0]
            test_preds[fs] = ev.loc[ev["split"] == "test", f"pred_{v}"].values
            ev_all = ev if fs == "all" else ev_all
            rows.append({"model": v, "display": display_name(v), "feature_set": fs,
                         "features": " ".join(feats) + (" +position" if use_pos else ""),
                         "n_features": len(feats) + 2 * use_pos,
                         **{k: s[k] for k in s.index if k[:4] in ("val_", "test")},
                         "params": json.dumps(params[v])})
        y_test = ev_all.loc[ev_all["split"] == "test", Y].values
        boot = paired_bootstrap(y_test, test_preds, reference="all", n_boot=N_BOOT, seed=SEED)
        boot = boot.rename(columns={"model": "feature_set"})[
            ["feature_set", "rmse_ci_lo", "rmse_ci_hi", "diff_vs_ref", "diff_ci_lo",
             "diff_ci_hi", "significant"]]
        out.append(pd.DataFrame(rows).merge(boot, on="feature_set"))
    return pd.concat(out, ignore_index=True).rename(columns={"diff_vs_ref": "test_diff_vs_all"})


def multi_seed(base: pd.DataFrame, variants: list[str]):
    """Repeat the full tune-on-val / evaluate-on-test comparison over several random splits."""
    per_seed, pooled = [], []
    for seed in SPLIT_SEEDS:
        df_s = build_data.data_split(base.drop(columns="split"), seed=seed)
        if seed == 0:  # sanity check: seed 0 reproduces the primary split
            assert (df_s["split"].values == base["split"].values).all()
        ev, *_ = run_comparison(df_s)
        s = summary_table(ev, variants)
        s["seed"] = seed
        s["selected_by_val"] = s["model"] == pick_best(s, LINEAR_MODELS + TREE_MODELS)
        per_seed.append(s)
        pooled.append(ev[ev["split"] == "test"].assign(seed=seed))
    per_seed = pd.concat(per_seed, ignore_index=True)

    ref = per_seed[per_seed["model"] == REFERENCE].set_index("seed")["test_rmse"]
    per_seed["test_diff_vs_ref"] = per_seed["test_rmse"] - per_seed["seed"].map(ref)
    summary = per_seed.groupby(["model", "display"], sort=False).agg(
        val_rmse_mean=("val_rmse", "mean"), val_rmse_std=("val_rmse", "std"),
        test_rmse_mean=("test_rmse", "mean"), test_rmse_std=("test_rmse", "std"),
        test_bias_mean=("test_bias", "mean"),
        test_diff_vs_ref_mean=("test_diff_vs_ref", "mean"),
        test_diff_vs_ref_std=("test_diff_vs_ref", "std"),
        seeds_beating_ref=("test_diff_vs_ref", lambda d: int((d < 0).sum())),
        times_selected_by_val=("selected_by_val", "sum"),
    ).reset_index()
    summary["n_seeds"] = len(SPLIT_SEEDS)
    return per_seed, summary, pd.concat(pooled, ignore_index=True)


def leakage_overlap(df: pd.DataFrame, scheme: str) -> dict:
    """How much do test rows 'see' the training data under a given split?"""
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    train_keys = set(zip(train["player_id"], train["season"]))
    prev_is_train_target = [(p, s - 1) in train_keys for p, s in zip(test["player_id"], test["season"])]
    next_is_train_row = [(p, s + 1) in train_keys for p, s in zip(test["player_id"], test["season"])]
    return {
        "scheme": scheme, "n_test": len(test),
        "test_player_also_in_train": int(test["player_id"].isin(train["player_id"]).sum()),
        # test row's features (season t-1 stats) are a training row's target
        "test_features_are_train_target": int(np.sum(prev_is_train_target)),
        # test row's target (season t) is a training row's features
        "test_target_is_train_feature": int(np.sum(next_is_train_row)),
    }


def error_breakdowns(ev_test: pd.DataFrame, variants: list[str], source: str) -> dict[str, pd.DataFrame]:
    pred_cols = {v: f"pred_{v}" for v in variants}
    out = {}
    for name, col in [("games_prev", "games_prev"), ("prior_tier", "prior_tier"),
                      ("actual_change", "actual_change")]:
        t = metrics_by_group(ev_test, pred_cols, Y, col)
        t.insert(0, "source", source)
        out[name] = t
    return out


def feature_importance(ev: pd.DataFrame, fitted: dict, best_linear: str, best_tree: str) -> pd.DataFrame:
    rows = []
    pipe = fitted[best_linear]
    names = pipe.named_steps["pre"].get_feature_names_out()
    for f, c in zip(names, pipe.named_steps["model"].coef_):
        rows.append({"model": best_linear, "kind": "standardized_coef", "feature": f,
                     "value": float(c), "std": np.nan})

    test = ev[ev["split"] == "test"]
    for v in [best_linear, best_tree]:
        X = design_matrix(test, FEATURE_SETS["all"], v.endswith("+pos"))
        r = permutation_importance(fitted[v], X, test[Y], scoring="neg_root_mean_squared_error",
                                   n_repeats=50, random_state=SEED)
        for f, m, s in zip(X.columns, r.importances_mean, r.importances_std):
            rows.append({"model": v, "kind": "permutation_rmse_increase", "feature": f,
                         "value": float(m), "std": float(s)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# LaTeX
# ----------------------------------------------------------------------------

def _tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _num(x: float, signed: bool = True) -> str:
    """Signed number with a proper math minus sign for LaTeX."""
    return (f"{x:+.3f}" if signed else f"{x:.3f}").replace("-", "$-$")


def _ci(point, lo, hi, star=False) -> str:
    return f"{_num(point)} [{_num(lo)}, {_num(hi)}]" + ("$^*$" if star else "")


def write_latex(rows: list[list[str]], header: list[str], align: str, caption: str,
                label: str, path: Path, wide: bool = False, midrules: tuple = ()) -> None:
    env = "table*" if wide else "table"
    lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\small",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append(r"\midrule")
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              rf"\end{{{env}}}", ""]
    path.write_text("\n".join(lines))


def latex_main(main: pd.DataFrame, n_test: int) -> None:
    rows = []
    for _, r in main.iterrows():
        rows.append([_tex(r["display"]), f"{r['val_rmse']:.3f}", f"{r['test_rmse']:.3f}",
                     f"[{r['rmse_ci_lo']:.3f}, {r['rmse_ci_hi']:.3f}]",
                     f"{r['test_mae']:.3f}", _num(r["test_bias"]),
                     "---" if r["model"] == REFERENCE else
                     _ci(r["diff_vs_ref"], r["diff_ci_lo"], r["diff_ci_hi"], r["significant"])])
    write_latex(
        rows, ["Model", "Val RMSE", "Test RMSE", "95\\% CI", "Test MAE", "Test bias",
               "$\\Delta$RMSE vs.\\ 3-yr avg [95\\% CI]"],
        "lcccccc",
        f"Main comparison on the primary random split (val/test $n={n_test}$ each). "
        "RMSE, MAE and bias in PPR points per game; bias $=$ mean(pred $-$ actual). "
        "Hyperparameters tuned on validation only. CIs from a paired bootstrap over test rows "
        f"({N_BOOT} replicates); $^*$ marks differences whose CI excludes zero.",
        "tab:main", LATEX / "main_table.tex", wide=True, midrules=(2,))


def latex_ablation(abl: pd.DataFrame) -> None:
    names = {"all": "All features", "no_target_share_carries": "$-$ target share, carries",
             "no_target_share": "$-$ target share", "no_carries": "$-$ carries",
             "rushing_only": "Rushing only", "receiving_only": "Receiving only"}
    rows, rules = [], []
    for i, (_, r) in enumerate(abl.iterrows()):
        if i and r["model"] != abl.iloc[i - 1]["model"]:
            rules.append(i)
        rows.append([_tex(r["display"]) if r["feature_set"] == "all" else "",
                     names[r["feature_set"]], f"{r['val_rmse']:.3f}", f"{r['test_rmse']:.3f}",
                     "---" if r["feature_set"] == "all" else
                     _ci(r["test_diff_vs_all"], r["diff_ci_lo"], r["diff_ci_hi"], r["significant"])])
    write_latex(
        rows, ["Model", "Features", "Val", "Test", "$\\Delta$ vs.\\ all [95\\% CI]"], "llccc",
        "Feature ablations (RMSE, PPR points per game). Each row is retrained and retuned on "
        "validation; the position setting is held fixed. $\\Delta$ is test RMSE minus the "
        "all-features model, paired bootstrap CI; $^*$ = CI excludes zero.",
        "tab:ablation", LATEX / "ablation_table.tex", midrules=tuple(rules))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main() -> None:
    for d in (TABLES, LATEX, PREDS):
        d.mkdir(parents=True, exist_ok=True)
    meta_cols = ["player_id", "player_name", "position", "season", "recent_team", "games",
                 "games_prev", "prior_ppg", "prior_tier", "actual_change", "split", Y]

    df = load_data()
    model_variants = [variant_name(m, p) for m in MODEL_SPECS for p in (False, True)]
    variants = list(BASELINES) + model_variants

    # 1. Main comparison on the primary split --------------------------------
    print("[1/6] main comparison")
    ev, fitted, params, tlog = run_comparison(df)
    main_tbl = summary_table(ev, variants)
    main_tbl["params"] = main_tbl["model"].map(lambda v: json.dumps(params.get(v, {})))
    boot = bootstrap_test(ev, variants, REFERENCE)
    main_tbl = main_tbl.merge(boot.drop(columns=["n", "rmse"]), on="model")
    main_tbl.to_csv(TABLES / "main_comparison.csv", index=False, float_format="%.4f")
    pd.DataFrame(tlog).assign(params=lambda d: d["params"].map(json.dumps)).to_csv(
        TABLES / "tuning_log.csv", index=False, float_format="%.4f")
    latex_main(main_tbl, int((ev["split"] == "test").sum()))

    best_linear = pick_best(main_tbl, LINEAR_MODELS)
    best_tree = pick_best(main_tbl, TREE_MODELS)
    best_overall = pick_best(main_tbl, LINEAR_MODELS + TREE_MODELS)
    print(f"      selected on val: linear={best_linear} tree={best_tree} overall={best_overall}")
    ev[meta_cols + [f"pred_{v}" for v in variants]].to_csv(
        PREDS / "primary_val_test.csv", index=False, float_format="%.4f")

    # 2. Temporal holdout ------------------------------------------------------
    print("[2/6] temporal holdout")
    df_t = temporal_split(df)
    ev_t, _, params_t, _ = run_comparison(df_t)
    temp_tbl = summary_table(ev_t, variants)
    temp_tbl = temp_tbl.merge(bootstrap_test(ev_t, variants, REFERENCE).drop(columns=["n", "rmse"]),
                              on="model")
    temp_tbl["random_split_test_rmse"] = temp_tbl["model"].map(main_tbl.set_index("model")["test_rmse"])
    temp_tbl["random_split_rank"] = temp_tbl["random_split_test_rmse"].rank().astype(int)
    temp_tbl["temporal_rank"] = temp_tbl["test_rmse"].rank().astype(int)
    temp_tbl["temporal_selected_by_val"] = temp_tbl["model"] == pick_best(temp_tbl, LINEAR_MODELS + TREE_MODELS)
    temp_tbl.to_csv(TABLES / "temporal_holdout.csv", index=False, float_format="%.4f")
    ev_t[meta_cols + [f"pred_{v}" for v in variants]].to_csv(
        PREDS / "temporal_val_test.csv", index=False, float_format="%.4f")

    pd.concat([boot.assign(scheme="random_seed0"),
               bootstrap_test(ev_t, variants, REFERENCE).assign(scheme="temporal")]).to_csv(
        TABLES / "bootstrap_ci.csv", index=False, float_format="%.4f")
    pd.DataFrame([leakage_overlap(df, "random_seed0"), leakage_overlap(df_t, "temporal")]).to_csv(
        TABLES / "leakage_overlap.csv", index=False)

    # 3. Per-position breakdown ----------------------------------------------
    pos = []
    for scheme, e in [("random_seed0", ev), ("temporal", ev_t)]:
        for split in ["val", "test"]:
            t = metrics_by_group(e[e["split"] == split], {v: f"pred_{v}" for v in variants}, Y, "position")
            pos.append(t.assign(scheme=scheme, split=split))

    # 4. Ablations -------------------------------------------------------------
    print("[3/6] ablations")
    abl = ablations(df, [best_linear, best_tree])
    abl.to_csv(TABLES / "ablations.csv", index=False, float_format="%.4f")
    latex_ablation(abl)

    # 5. Multi-seed ------------------------------------------------------------
    print("[4/6] multi-seed (10 random splits)")
    per_seed, ms_summary, pooled = multi_seed(df, variants)
    per_seed.to_csv(TABLES / "multiseed_per_seed.csv", index=False, float_format="%.4f")
    ms_summary.to_csv(TABLES / "multiseed_summary.csv", index=False, float_format="%.4f")
    pooled[meta_cols + ["seed"] + [f"pred_{v}" for v in variants]].to_csv(
        PREDS / "multiseed_pooled_test.csv", index=False, float_format="%.4f")

    # Per-position table (written here so it can include the pooled 10-seed test rows)
    t = metrics_by_group(pooled, {v: f"pred_{v}" for v in variants}, Y, "position")
    pos.append(t.assign(scheme=f"pooled_{len(SPLIT_SEEDS)}_seeds", split="test"))
    pos = pd.concat(pos, ignore_index=True)
    pos.insert(1, "display", pos["model"].map(display_name))
    pos.to_csv(TABLES / "by_position.csv", index=False, float_format="%.4f")

    # 6. Error analysis --------------------------------------------------------
    print("[5/6] error analysis")
    test = ev[ev["split"] == "test"]
    parts = [error_breakdowns(test, variants, "primary_test (n=222)"),
             error_breakdowns(pooled, variants, f"pooled_test_{len(SPLIT_SEEDS)}_seeds (n={len(pooled)})")]
    for name in parts[0]:
        t = pd.concat([p[name] for p in parts], ignore_index=True)
        t.insert(2, "display", t["model"].map(display_name))
        t.to_csv(TABLES / f"residuals_by_{name}.csv", index=False, float_format="%.4f")

    misses = test.assign(pred=test[f"pred_{best_overall}"],
                         residual=test[f"pred_{best_overall}"] - test[Y],
                         pred_three_year_avg=test["pred_three_year_avg"])
    misses = misses.reindex(misses["residual"].abs().sort_values(ascending=False).index).head(10)
    misses.insert(0, "model", best_overall)
    misses[["model", "player_name", "position", "season", "recent_team", "games", "games_prev",
            "prior_ppg", Y, "pred", "residual", "pred_three_year_avg"]].to_csv(
        TABLES / "top_misses.csv", index=False, float_format="%.2f")

    print("[6/6] feature importance")
    feature_importance(ev, fitted, best_linear, best_tree).to_csv(
        TABLES / "feature_importance.csv", index=False, float_format="%.4f")

    info = {
        "selected_on_validation": {"best_linear": best_linear, "best_tree": best_tree,
                                   "best_overall": best_overall},
        "hyperparameters": params, "hyperparameters_temporal": params_t, "n_bootstrap": N_BOOT, "split_seeds": SPLIT_SEEDS,
        "temporal_split": TEMPORAL, "seed": SEED,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__},
    }
    (RESULTS / "run_info.json").write_text(json.dumps(info, indent=2))

    cols = ["display", "val_rmse", "test_rmse", "test_mae", "test_bias", "diff_vs_ref",
            "diff_ci_lo", "diff_ci_hi", "significant"]
    print("\n=== Main comparison (primary split) ===")
    print(main_tbl[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    # The data are tiny, so OpenMP threading in HistGradientBoosting costs more
    # than it saves (~8x slower). One thread gives identical predictions.
    with threadpool_limits(limits=1, user_api="openmp"):
        main()
