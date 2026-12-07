# Fantasy-Projections

CSCI 3345 course project: predicting next-season PPR fantasy points per game for
RBs, WRs and TEs from the prior season's per-game stats and comparing
simple learned models to naive baselines.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

Dependencies: pandas, numpy, scikit-learn, matplotlib (see `requirements.txt`;
tested with Python 3.12.5). Library versions used for the committed results are
recorded in `results/run_info.json`.

## Data

Season-level player stats are from [nflverse](https://github.com/nflverse/nflverse-data/releases/tag/player_stats)
(`player_stats_season_<year>.csv`, 2005–2024, regular season only). The raw files
are committed in `data/raw/`; `src/data_import.py` downloads any season that is
missing.

**Dataset definition** (`src/build_data.py`):
- Target seasons are 2006–2024, positions are RB/WR/TE. A row is player *p* in season *t*.
- Data is only kept if a player played ≥12 games in both *t* and *t−1* (this also excludes rookies).
- Features: season *t−1* rushing yards per game, rushing TDs, carries, targets,
  receptions, receiving yards, receiving TDs, and target share. Optionally a
  position one-hot (RB, TE; WR is the reference).
- Target: PPR points per game in season *t* (`fantasy_points_ppr / games`).
- 2,217 total rows. Primary split: a random 80/10/10 **row** split (seed 0) → 1,773 / 222 / 222.
  (It is not stratified by season.)

## Reproducing the results

From the repo root:

```bash
python3 run_experiments.py            # everything, from raw data (about 3 minutes)
python3 run_experiments.py --figures  # only redraw figures from the saved CSVs
```

This runs in order:

| Step | Script | Produces |
|---|---|---|
| 1 | `src/data_import.py` | `data/player_stats_all.csv` |
| 2 | `src/build_data.py` | `data/model_table.csv`, `data/{train,val,test}.csv` |
| 3 | `src/baseline.py` | `results/tables/baseline_results.csv`, `baseline_by_pos.csv` |
| 4 | `src/experiments.py` | everything else in `results/` (except breakout tables) |
| 5 | `src/breakout.py` | `results/tables/breakout_*.csv` |
| 6 | `src/figures.py` | `figures/` |

All randomness is seeded (`SEED = 0`). Two consecutive runs produce byte-identical outputs.

## Methods in brief

<<<<<<< HEAD
- **Baselines:** last season's PPG, and the mean of the last 1–3 available seasons with ≥12 games.
- **Models** (`src/models.py`): linear regression, ridge and random forest, each with
  and without the position one-hot. Linear models use
=======
- **Baselines:** predicting last season's PPG again, and predicting the mean of the last 1–3 available seasons with ≥12 games.
- **Models** (`src/models.py`): linear regression, ridge,
  random forest, each one with and without the position one-hot. Linear models use
>>>>>>> 207d0f16d0a15f180b6fc6245bbbe59fa3e54159
  standardized features. Models are fit on train only.
- **Tuning protocol:** every hyperparameter (small grids in `src/models.py`) and every
  "best model" choice is made by **validation** RMSE. The test split is only scored
  for the resulting configurations. `results/tables/tuning_log.csv` lists every config that was tried.
- **Metrics** (`src/evaluation.py`): RMSE (primary), MAE, bias = mean(pred − actual)
  (positive means overprediction). All metrics are in PPR points per game.
- **Robustness:** paired bootstrap (2,000 resamples of test rows) for RMSE and for
  ΔRMSE vs. the 3-year average; the whole tune-and-test comparison repeated over 10
  random split seeds (0–9; seed 0 is the primary split); a temporal holdout
  (train 2006–2019, val 2020–2021, test 2022–2024) next to the random split.
- **Ablations:** the best linear and best tree model (picked on validation) are retrained
  and retuned with target share and/or carries removed, and with rushing-only and
  receiving-only feature groups. The position setting stays fixed.

- **Breakout experiment** (`src/breakout.py`): a separate yes/no question, since the
  regression models never predict large jumps. Two labels: `jump4` (PPG rises 4+ from
  *t−1* to *t*; 301 rows) and `top_tier` (top-24 RB/WR or top-12 TE finish in total PPR
  points in *t* after finishing outside that tier in *t−1*; 283 rows). Logistic
  regression with C tuned on validation PR-AUC, on two feature sets: the base features
  (+ position) and base + breakout features from the raw nflverse files (prior PPG,
  air-yards share, WOPR, RACR, yards per target/carry, EPA per game, *t−2*→*t−1* trends
  in target share and PPG, prior positional finish). Scored by PR-AUC, ROC-AUC and
  precision@20 on the same 10 random splits and the temporal holdout, next to a no-model
  ranking (lowest prior PPG for `jump4`; best prior finish outside the tier for `top_tier`).

## Output files

`results/tables/`

| File | Contents |
|---|---|
| `main_comparison.csv` | Val and test RMSE/MAE/bias for every baseline and model, tuned hyperparameters, bootstrap CIs, ΔRMSE vs. 3-yr average |
| `bootstrap_ci.csv` | Paired-bootstrap CIs for the primary random split and for the temporal holdout |
| `by_position.csv` | Metrics by position for every model: primary split (val, test), temporal holdout (val, test), and test rows pooled over the 10 seeds |
| `ablations.csv` | Ablation results with ΔRMSE vs. all features and a paired-bootstrap CI |
| `multiseed_summary.csv` | Mean ± SD val/test RMSE over 10 random splits, how many seeds beat the 3-yr average, how often each model would be picked on val |
| `multiseed_per_seed.csv` | The same, one row per seed and model |
| `temporal_holdout.csv` | Temporal-holdout metrics and CIs, with the random-split test RMSE and ranks next to them |
| `leakage_overlap.csv` | How many test rows share a player or a season with training rows, for each split scheme |
| `residuals_by_prior_tier.csv` | Bias/RMSE by prior-season PPG tier (primary test, and pooled 10-seed test) |
| `residuals_by_games_prev.csv` | Bias/RMSE by games played in *t−1* (12–17) |
| `residuals_by_actual_change.csv` | Bias/RMSE by the actual year-over-year change in PPG (breakouts and declines) |
| `top_misses.csv` | The 10 largest test errors of the val-selected best model |
| `feature_importance.csv` | Standardized ridge coefficients; permutation importance (test) for the best linear and best tree model |
| `tuning_log.csv` | Validation RMSE for every hyperparameter configuration tried |
| `baseline_results.csv`, `baseline_by_pos.csv` | Checkpoint baseline tables (from `baseline.py`) |
| `breakout_summary.csv` | Breakout experiment: PR-AUC, ROC-AUC, precision@20 per label and method (mean ± SD over 10 splits, and temporal holdout) |
| `breakout_per_split.csv` | The same, one row per split |
| `breakout_coefficients.csv` | Standardized logistic coefficients of the extended model (temporal training data) |
| `breakout_top20_temporal.csv` | The 20 highest-scored 2022–24 player-seasons for each label and model |

`results/latex/`: `main_table.tex` and `ablation_table.tex` (booktabs; add
`\usepackage{booktabs}` to the preamble). Main table uses `table*` (full width).

`results/predictions/`: row-level predictions of every model for the primary split,
the temporal holdout, and the pooled 10-seed test rows. `figures.py` reads these.

`results/run_info.json`: models selected on validation, all tuned hyperparameters, library versions.

`figures/` (PNG at 200 dpi, plus PDF):

| File | Shows |
|---|---|
| `pred_vs_actual` | Predicted vs. actual on the test set, colored by position: 3-yr average and the best model |
| `rmse_by_position` | Test RMSE by position for every model and baseline |
| `bias_by_position` | Bias by position under the primary, temporal and pooled 10-seed evaluations |
| `ablations` | Ablation RMSEs (test with CI, val as a marker) |
| `feature_importance` | Ridge standardized coefficients, and permutation importance for ridge and the best tree model |
| `residuals_vs_prior_ppg` | Residuals vs. prior-season PPG, with mean residual per tier |
| `rmse_diff_vs_baseline` | ΔRMSE vs. 3-yr average with CIs, under all three evaluation schemes |

## Limitations

- The ≥12-games filter is applied to the target season *t* as well, which uses
  information not available before the season. The evaluated model therefore
  predicts per-game production *for players who go on to stay healthy*. It is not
  a draft-day forecast without changes (for example, dropping the season-*t* filter or
  predicting games played separately).
- With a random row split, the same player appears in train and test in different
  seasons, and a test row's features can be a training row's target
  (`leakage_overlap.csv`). The temporal holdout checks whether this changes conclusions.
- The test set is small (222 rows; 51–109 per position), so single-split differences
  of ~0.1 PPG are within noise. See the bootstrap and multi-seed tables.
- Features are only box-score rates from one prior season. Age, team context,
  depth-chart changes and coaching changes are not modeled.

## AI tool disclosure

AI tools (Claude Code) helped write the experiment code in this repository:
`src/models.py`, `src/evaluation.py`, `src/experiments.py`, `src/figures.py`,
`src/breakout.py` (written with Claude),
`run_experiments.py`, and small fixes to `src/build_data.py` / `src/data_import.py`.
They also helped write this README. The team reviewed and edited the code and is responsible for the analysis and its
interpretation. All reported numbers are produced by the scripts above.
