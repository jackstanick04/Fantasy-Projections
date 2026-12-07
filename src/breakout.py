"""Breakout experiment: can we flag RB/WR/TE player-seasons that break out?

Uses the same rows (data/model_table.csv) and split logic as the main experiments,
plus extra season t-1 features from the raw nflverse files. Two breakout labels:

  jump4      PPR points per game rise by 4+ from season t-1 to t
  top_tier   finishes top-24 (RB, WR) or top-12 (TE) in total PPR points in
             season t after finishing outside that tier in t-1

Model: logistic regression (standardized features), C tuned on validation PR-AUC.
Evaluated on the 10 random splits (seeds 0-9, seed 0 = primary split) and on the
temporal holdout (train 2006-19, val 2020-21, test 2022-24). Each label is also
scored by a no-model ranking (lowest prior PPG for jump4; best prior finish outside
the tier for top_tier), so the model has a bar to clear.

    python src/breakout.py      (run after build_data.py)

Writes results/tables/breakout_{summary,per_split,coefficients,top20_temporal}.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent  # repo root (this file lives in src/)
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "tables"

JUMP = 4.0                                   # PPG rise for the jump4 label
TIER = {"RB": 24, "WR": 24, "TE": 12}        # fantasy-relevant finish for top_tier
K = 20                                       # precision@K
SEEDS = range(10)
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]

BASE = ["rushing_yards", "rushing_tds", "carries", "targets", "receptions",
        "receiving_yards", "receiving_tds", "target_share", "pos_RB", "pos_TE"]
NEW = ["prior_ppg", "air_yards_share", "wopr", "racr", "yds_per_target",
       "yds_per_carry", "rec_epa_pg", "rush_epa_pg",
       "target_share_trend", "ppg_trend", "no_t2", "log_rank_t1", "in_tier_t1"]
FEATURE_SETS = {"Base features": BASE, "Base + breakout features": BASE + NEW}

LABELS = ["jump4", "top_tier"]


def load_raw() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted(RAW.glob("player_stats_season_*.csv"))],
                   ignore_index=True)
    df = df[df["season_type"] == "REG"].copy()
    g = df["games"].replace(0, np.nan)
    df["ppg"] = df["fantasy_points_ppr"] / g
    df["yds_per_target"] = df["receiving_yards"] / df["targets"].replace(0, np.nan)
    df["yds_per_carry"] = df["rushing_yards"] / df["carries"].replace(0, np.nan)
    df["rec_epa_pg"] = df["receiving_epa"] / g
    df["rush_epa_pg"] = df["rushing_epa"] / g
    # positional finish by total PPR points, among everyone at the position that season
    df["pos_rank"] = df.groupby(["season", "position"])["fantasy_points_ppr"].rank(
        ascending=False, method="min")
    df["in_tier"] = df["pos_rank"] <= df["position"].map(TIER)
    return df


def build(table: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    r = raw[["player_id", "season", "games", "ppg", "target_share", "air_yards_share",
             "wopr", "racr", "yds_per_target", "yds_per_carry", "rec_epa_pg",
             "rush_epa_pg", "in_tier", "pos_rank"]]
    t0 = r[["player_id", "season", "in_tier", "pos_rank"]]            # season t (label only)
    t1 = (r.drop(columns="target_share")
           .rename(columns={"ppg": "prior_ppg", "games": "games_t1",
                            "in_tier": "in_tier_t1", "pos_rank": "pos_rank_t1"}))
    t1 = t1.assign(season=t1["season"] + 1)
    t2 = r[["player_id", "season", "games", "ppg", "target_share"]].rename(
        columns={"games": "games_t2", "ppg": "ppg_t2", "target_share": "ts_t2"})
    t2 = t2.assign(season=t2["season"] + 2)

    d = (table.merge(t0, on=["player_id", "season"], how="left")
              .merge(t1, on=["player_id", "season"], how="left")
              .merge(t2, on=["player_id", "season"], how="left"))
    assert len(d) == len(table), "duplicate player-season rows in raw data"

    ok_t2 = d["games_t2"].fillna(0) >= 8            # need a real t-2 season to trust a trend
    d["no_t2"] = (~ok_t2).astype(int)
    d["target_share_trend"] = np.where(ok_t2, d["target_share"] - d["ts_t2"], 0.0)
    d["ppg_trend"] = np.where(ok_t2, d["prior_ppg"] - d["ppg_t2"], 0.0)
    d["racr"] = d["racr"].clip(-2, 4)                # racr explodes on tiny air-yard totals
    d["in_tier_t1"] = d["in_tier_t1"].fillna(False).astype(int)
    d["log_rank_t1"] = np.log(d["pos_rank_t1"].fillna(d["pos_rank_t1"].max()))
    d["pos_RB"] = (d["position"] == "RB").astype(int)
    d["pos_TE"] = (d["position"] == "TE").astype(int)
    for c in NEW:
        d[c] = d[c].fillna(0.0)                      # e.g. RBs with no targets

    d["jump4"] = (d["y_ppr_per_game"] - d["prior_ppg"] >= JUMP).astype(int)
    d["top_tier"] = (d["in_tier"].fillna(False).astype(bool)
                     & (d["in_tier_t1"] == 0)).astype(int)
    return d


def split_random(d: pd.DataFrame, seed: int) -> pd.Series:
    """Same logic as data_split() in src/build_data.py."""
    train, temp = train_test_split(d, test_size=0.2, random_state=seed)
    val, test = train_test_split(temp, test_size=0.5, random_state=seed)
    s = pd.Series("train", index=d.index)
    s[val.index] = "val"
    s[test.index] = "test"
    return s


def split_temporal(d: pd.DataFrame) -> pd.Series:
    return pd.Series(np.select([d["season"] <= 2019, d["season"] <= 2021],
                               ["train", "val"], "test"), index=d.index)


def precision_at_k(y, score, k=K) -> float:
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(np.mean(np.asarray(y)[top]))


def scores(y, s) -> dict:
    return {"n_test": len(y), "positives": int(np.sum(y)), "base_rate": float(np.mean(y)),
            "pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
            "prec_at_20": precision_at_k(y, s)}


def fit_eval(d, split, feats, label):
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    best = None
    for C in C_GRID:                                  # tuned on validation only
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        m.fit(d.loc[tr, feats], d.loc[tr, label])
        ap = average_precision_score(d.loc[va, label], m.predict_proba(d.loc[va, feats])[:, 1])
        if best is None or ap > best[0]:
            best = (ap, C, m)
    _, C, m = best
    p = m.predict_proba(d.loc[te, feats])[:, 1]
    return {"C": C, **scores(d.loc[te, label].to_numpy(), p)}, m, p


def heuristic(d, label) -> pd.Series:
    """No-model rankings the classifier has to beat."""
    if label == "jump4":          # lowest prior PPG first (bounce-back candidates)
        return -d["prior_ppg"]
    # top_tier: "next man up" -- best prior finish among players outside the tier
    return np.where(d["in_tier_t1"] == 1, -1e6, -d["pos_rank_t1"].fillna(1e5))


HEURISTIC_NAME = {"jump4": "No model: lowest prior PPG",
                  "top_tier": "No model: next man up (best finish outside tier)"}


def run_label(d, label):
    rows, tops = [], []
    heur = pd.Series(heuristic(d, label), index=d.index)
    methods = {**FEATURE_SETS, HEURISTIC_NAME[label]: None}
    for name, feats in methods.items():
        for scheme in ["random"] * len(SEEDS) + ["temporal"]:
            seed = len([r for r in rows if r["method"] == name and r["scheme"] == "random"])
            split = split_temporal(d) if scheme == "temporal" else split_random(d, seed)
            te = split == "test"
            if feats is None:
                r, p = {"C": np.nan, **scores(d.loc[te, label].to_numpy(), heur[te])}, heur[te]
            else:
                r, _, p = fit_eval(d, split, feats, label)
            rows.append({"label": label, "method": name, "scheme": scheme,
                         "seed": seed if scheme == "random" else -1, **r})
            if scheme == "temporal" and feats is not None:
                tops.append(d[te].assign(score=np.asarray(p), method=name)
                            .sort_values("score", ascending=False).head(K))
    res = pd.DataFrame(rows)
    _, m, _ = fit_eval(d, split_temporal(d), BASE + NEW, label)
    coef = pd.Series(m[-1].coef_[0], index=BASE + NEW).sort_values()
    return res, pd.concat(tops), coef


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    metrics = ["base_rate", "pr_auc", "roc_auc", "prec_at_20"]
    g = res[res.scheme == "random"].groupby(["label", "method"], sort=False)[metrics]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd"))
    tmp = (res[res.scheme == "temporal"].set_index(["label", "method"])
           [["positives"] + metrics].add_prefix("temporal_"))
    return out.join(tmp)


def main():
    d = build(pd.read_csv(ROOT / "data" / "model_table.csv"), load_raw())
    print(f"rows: {len(d)}")
    for label in LABELS:
        print(f"  {label}: {d[label].sum()} positives ({d[label].mean():.1%}); by position "
              + ", ".join(f"{k} {v}" for k, v in d.groupby('position')[label].sum().items()))

    all_res, all_tops, all_coef = [], [], []
    for label in LABELS:
        res, tops, coef = run_label(d, label)
        all_res.append(res)
        all_tops.append(tops.assign(label=label))
        all_coef.append(coef.rename("coef").to_frame().assign(label=label))
    res = pd.concat(all_res, ignore_index=True)
    summary = summarize(res)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("\nRandom splits = mean over 10 seeds; temporal = 2022-24 test set")
    print(summary[["base_rate_mean", "pr_auc_mean", "prec_at_20_mean", "roc_auc_mean",
                   "temporal_positives", "temporal_base_rate", "temporal_pr_auc",
                   "temporal_prec_at_20", "temporal_roc_auc"]].round(3).to_string())

    OUT.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(OUT / "breakout_per_split.csv", index=False)
    summary.round(4).to_csv(OUT / "breakout_summary.csv")
    pd.concat(all_coef).rename_axis("feature").round(4).to_csv(OUT / "breakout_coefficients.csv")
    cols = ["label", "method", "player_id", "position", "season", "recent_team",
            "prior_ppg", "y_ppr_per_game", "pos_rank_t1", "pos_rank", "score", "jump4", "top_tier"]
    pd.concat(all_tops)[cols].round(4).to_csv(OUT / "breakout_top20_temporal.csv", index=False)


if __name__ == "__main__":
    main()
