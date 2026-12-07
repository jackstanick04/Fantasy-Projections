"""
Presentation/report figures. Reads only the CSVs written by experiments.py,
so figures can be restyled without rerunning any model.

Output: figures/<name>.png (200 dpi) and figures/<name>.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT    = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TABLES, PREDS = RESULTS / "tables", RESULTS / "predictions"
FIG_DIR = ROOT / "figures"
Y = "y_ppr_per_game"

# Palette: first three categorical slots of a CVD-validated order (blue, orange,
# aqua); every colored figure also has a legend and a second encoding (marker
# shape or position) so identity never relies on color alone.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
NEUTRAL, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
POS_STYLE = {"RB": (C1, "o"), "WR": (C2, "s"), "TE": (C3, "^")}

ORDER = ["last_season", "three_year_avg", "linreg", "linreg+pos", "ridge", "ridge+pos",
         "hgb", "hgb+pos", "rf", "rf+pos"]
DISPLAY = {"last_season": "Last season", "three_year_avg": "3-yr average",
           "linreg": "Linear reg.", "ridge": "Ridge", "hgb": "Grad. boosting", "rf": "Random forest"}
BASELINES = {"last_season", "three_year_avg"}

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def name(v: str) -> str:
    base, _, pos = v.partition("+")
    return DISPLAY[base] + (" + pos." if pos else "")


def bar_color(v: str) -> str:
    return NEUTRAL if v in BASELINES else C1


def save(fig, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200)
    # No CreationDate, so reruns produce byte-identical PDFs
    fig.savefig(FIG_DIR / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"  wrote figures/{stem}.png/.pdf")


# ----------------------------------------------------------------------------

def pred_vs_actual(preds: pd.DataFrame, best: str) -> None:
    test = preds[preds["split"] == "test"]
    lim = (0, max(test[Y].max(), test[[f"pred_three_year_avg", f"pred_{best}"]].max().max()) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharex=True, sharey=True)
    for ax, model in zip(axes, ["three_year_avg", best]):
        for pos, (c, m) in POS_STYLE.items():
            sub = test[test["position"] == pos]
            ax.scatter(sub[f"pred_{model}"], sub[Y], s=36, c=c, marker=m, alpha=0.8,
                       edgecolors="white", linewidths=0.6, label=f"{pos} (n={len(sub)})")
        ax.plot(lim, lim, color=TEXT2, lw=1.2, ls="--", zorder=0)
        err = test[f"pred_{model}"] - test[Y]
        ax.set_title(f"{name(model)}\nRMSE {np.sqrt((err ** 2).mean()):.2f}, bias {err.mean():+.2f}")
        ax.set_xlabel("Predicted PPR points / game")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    axes[0].set_ylabel("Actual PPR points / game")
    axes[0].legend(loc="upper left", handletextpad=0.2)
    fig.suptitle("Predicted vs. actual, primary test split (n=222); dashed line = perfect prediction",
                 fontsize=13, color=TEXT2, y=1.02)
    save(fig, "pred_vs_actual")


def rmse_by_position(pos: pd.DataFrame) -> None:
    sub = pos[(pos["scheme"] == "random_seed0") & (pos["split"] == "test")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5), sharey=True)
    ypos = np.arange(len(ORDER))[::-1]
    for ax, p in zip(axes, ["RB", "WR", "TE"]):
        d = sub[sub["position"] == p].set_index("model").loc[ORDER]
        ax.barh(ypos, d["rmse"], color=[bar_color(v) for v in ORDER], height=0.72)
        for y, r in zip(ypos, d["rmse"]):
            ax.text(r + 0.04, y, f"{r:.2f}", va="center", fontsize=11, color=TEXT)
        ax.set_title(f"{p} (n={int(d['n'].iloc[0])})")
        ax.set_xlim(0, d["rmse"].max() * 1.18)
        ax.set_xlabel("Test RMSE (PPR pts / game)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [name(v) for v in ORDER])
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=NEUTRAL), plt.Rectangle((0, 0), 1, 1, color=C1)],
               labels=["Baseline", "Learned model"], loc="upper center", ncol=2,
               bbox_to_anchor=(0.55, 1.05))
    save(fig, "rmse_by_position")


def bias_by_position(pos: pd.DataFrame) -> None:
    """Does the RB overprediction go away? Same models, three evaluation schemes."""
    models = ["three_year_avg", "ridge", "ridge+pos", "rf+pos"]
    schemes = [("random_seed0", "Primary random test (n=222)", C1, "o"),
               ("temporal", "Temporal test 2022-24 (n=398)", C2, "s"),
               ("pooled_10_seeds", "Pooled test, 10 random splits (n=2,220)", C3, "^")]
    sub = pos[pos["split"] == "test"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True)
    ypos = np.arange(len(models))[::-1]
    for ax, p in zip(axes, ["RB", "WR", "TE"]):
        ax.axvline(0, color=TEXT2, lw=1)
        for k, (sch, label, c, m) in enumerate(schemes):
            d = sub[(sub["scheme"] == sch) & (sub["position"] == p)].set_index("model").loc[models]
            ax.scatter(d["bias"], ypos + (1 - k) * 0.22, color=c, marker=m, s=70,
                       edgecolors="white", linewidths=0.8, label=label, zorder=3)
        ax.set_title(p)
        ax.set_xlabel("Bias = mean(pred - actual)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [name(v) for v in models])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.5, -0.04, "Right of zero = overpredicts that position", ha="center", color=TEXT2)
    save(fig, "bias_by_position")


def ablations(abl: pd.DataFrame) -> None:
    labels = {"all": "All features", "no_target_share_carries": "- target share & carries",
              "no_target_share": "- target share", "no_carries": "- carries",
              "rushing_only": "Rushing only", "receiving_only": "Receiving only"}
    models = list(dict.fromkeys(abl["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(13, 5), sharey=True)
    for ax, mdl in zip(np.atleast_1d(axes), models):
        d = abl[abl["model"] == mdl].set_index("feature_set").loc[list(labels)]
        ypos = np.arange(len(d))[::-1]
        colors = [NEUTRAL if fs == "all" else C1 for fs in d.index]
        ax.barh(ypos, d["test_rmse"], color=colors, height=0.68)
        ax.errorbar(d["test_rmse"], ypos, xerr=[d["test_rmse"] - d["rmse_ci_lo"], d["rmse_ci_hi"] - d["test_rmse"]],
                    fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=3)
        ax.scatter(d["val_rmse"], ypos, marker="D", s=46, color=C2, edgecolors="white", zorder=4)
        ax.axvline(d.loc["all", "test_rmse"], color=TEXT2, ls="--", lw=1)
        ax.set_title(name(mdl))
        ax.set_xlabel("RMSE (PPR pts / game)")
        ax.set_xlim(0, max(d["rmse_ci_hi"].max(), d["val_rmse"].max()) * 1.05)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(ypos, [labels[fs] for fs in d.index])
    h = [plt.Rectangle((0, 0), 1, 1, color=NEUTRAL), plt.Rectangle((0, 0), 1, 1, color=C1),
         plt.Line2D([], [], marker="D", ls="none", color=C2, mec="white", ms=8)]
    l = ["All features (reference, dashed line)", "Ablated feature set", "Validation RMSE"]
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.07))
    fig.text(0.55, -0.03, "Bars: test RMSE with 95% bootstrap CI. Every row retrained and retuned on validation.",
             ha="center", color=TEXT2, fontsize=11)
    save(fig, "ablations")


def feature_importance(fi: pd.DataFrame) -> None:
    pretty = {"rushing_yards": "Rush yds/g", "rushing_tds": "Rush TD/g", "carries": "Carries/g",
              "targets": "Targets/g", "receptions": "Receptions/g", "receiving_yards": "Rec yds/g",
              "receiving_tds": "Rec TD/g", "target_share": "Target share",
              "pos_RB": "Position: RB", "pos_TE": "Position: TE"}
    panels = [(m, k) for m, k in fi[["model", "kind"]].drop_duplicates().itertuples(index=False)]
    titles = {"standardized_coef": "coefficient per 1 SD\n(PPR pts / game)",
              "permutation_rmse_increase": "permutation importance\n(test RMSE increase)"}
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5.2))
    for ax, (m, k) in zip(axes, panels):
        d = fi[(fi["model"] == m) & (fi["kind"] == k)].iloc[::-1]
        ypos = np.arange(len(d))
        ax.barh(ypos, d["value"], color=C1 if k == "standardized_coef" else C2, height=0.68,
                xerr=None if d["std"].isna().all() else d["std"],
                error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 2})
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_yticks(ypos, [pretty[f] for f in d["feature"]])
        ax.set_title(f"{name(m)}: {titles[k]}", fontsize=13)
        ax.grid(axis="y", visible=False)
    fig.text(0.5, -0.03, "Error bars: SD over 50 permutation repeats. Correlated features "
             "(targets, receptions, rec. yards) share credit, so individual values understate them.",
             ha="center", color=TEXT2, fontsize=11)
    fig.tight_layout()
    save(fig, "feature_importance")


def residuals_vs_prior(preds: pd.DataFrame, pooled: pd.DataFrame, models: list[str]) -> None:
    bins = [0, 6, 10, 14, 18, 31]
    test = preds[preds["split"] == "test"]
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), sharey=True)
    for ax, m in zip(axes, models):
        res = test[f"pred_{m}"] - test[Y]
        ax.scatter(test["prior_ppg"], res, s=18, color=NEUTRAL, alpha=0.6, edgecolors="none",
                   label="Primary test rows (n=222)")
        r_pool = pooled[f"pred_{m}"] - pooled[Y]
        g = r_pool.groupby(pd.cut(pooled["prior_ppg"], bins, right=False), observed=True)
        mids = [iv.mid for iv in g.mean().index]
        ax.plot(mids, g.mean().values, color=C1, lw=2, marker="o", ms=8,
                label="Mean residual by tier, pooled 10 splits (n=2,220)")
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_title(name(m))
        ax.set_xlabel("Prior-season PPR points / game")
        ax.set_ylim(-14, 14)
    axes[0].set_ylabel("Residual = pred - actual")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.04, "Above zero = overpredicts. Tiers: <6, 6-10, 10-14, 14-18, 18+ PPG.",
             ha="center", color=TEXT2)
    save(fig, "residuals_vs_prior_ppg")


def rmse_diff_ci(boot: pd.DataFrame, ms: pd.DataFrame) -> None:
    """Forest plot: RMSE difference vs. the 3-yr average under each evaluation scheme."""
    models = [v for v in ORDER if v != "three_year_avg"]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ypos = np.arange(len(models))[::-1]
    specs = [("random_seed0", "Primary random split: bootstrap 95% CI", C1, "o"),
             ("temporal", "Temporal holdout: bootstrap 95% CI", C2, "s")]
    for k, (sch, label, c, m) in enumerate(specs):
        d = boot[boot["scheme"] == sch].set_index("model").loc[models]
        y = ypos + (1 - k) * 0.25
        ax.errorbar(d["diff_vs_ref"], y, xerr=[d["diff_vs_ref"] - d["diff_ci_lo"], d["diff_ci_hi"] - d["diff_vs_ref"]],
                    fmt=m, color=c, ms=8, mec="white", elinewidth=2, capsize=0, label=label)
    d = ms.set_index("model").loc[models]
    ax.errorbar(d["test_diff_vs_ref_mean"], ypos - 0.25, xerr=d["test_diff_vs_ref_std"], fmt="^", color=C3,
                ms=8, mec="white", elinewidth=2, capsize=0, label="10 random splits: mean ± SD")
    ax.axvline(0, color=TEXT, lw=1.2)
    ax.set_yticks(ypos, [name(v) for v in models])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test RMSE minus 3-yr average RMSE (PPR pts / game)\n← better than 3-yr average     worse →")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.17), ncol=1)
    save(fig, "rmse_diff_vs_baseline")


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    info = json.loads((RESULTS / "run_info.json").read_text())["selected_on_validation"]
    preds = pd.read_csv(PREDS / "primary_val_test.csv")
    pooled = pd.read_csv(PREDS / "multiseed_pooled_test.csv")
    pos = pd.read_csv(TABLES / "by_position.csv")

    pred_vs_actual(preds, info["best_overall"])
    rmse_by_position(pos)
    bias_by_position(pos)
    ablations(pd.read_csv(TABLES / "ablations.csv"))
    feature_importance(pd.read_csv(TABLES / "feature_importance.csv"))
    residuals_vs_prior(preds, pooled, ["three_year_avg", info["best_linear"], info["best_tree"]])
    rmse_diff_ci(pd.read_csv(TABLES / "bootstrap_ci.csv"), pd.read_csv(TABLES / "multiseed_summary.csv"))


if __name__ == "__main__":
    main()
