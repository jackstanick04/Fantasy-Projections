"""
Model definitions, feature sets, and validation-set tuning.

Every model is fit on the train split only. Hyperparameters are chosen by
validation RMSE; the test split is never looked at here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import rmse

SEED = 0

# Season t-1 per-game features (same columns as build_data.FEATURE_COLS).
RUSHING   = ["rushing_yards", "rushing_tds", "carries"]
RECEIVING = ["targets", "receptions", "receiving_yards", "receiving_tds", "target_share"]
ALL_FEATURES = RUSHING + RECEIVING

# Position one-hot. WR (the largest group) is the reference category, so
# linear models with an intercept stay identifiable and the pos_* coefficients
# read as "PPG relative to a WR with the same stats".
POSITION_DUMMIES = ["pos_RB", "pos_TE"]

FEATURE_SETS = {
    "all":                    ALL_FEATURES,
    "no_target_share_carries": [f for f in ALL_FEATURES if f not in ("target_share", "carries")],
    "no_target_share":        [f for f in ALL_FEATURES if f != "target_share"],
    "no_carries":             [f for f in ALL_FEATURES if f != "carries"],
    "rushing_only":           RUSHING,
    "receiving_only":         RECEIVING,
}

# name -> (estimator factory, hyperparameter grid). Grids are kept small on purpose.
MODEL_SPECS = {
    "linreg": (lambda p: LinearRegression(), [{}]),
    "ridge":  (lambda p: Ridge(**p), [{"alpha": float(a)} for a in np.logspace(-2, 3, 21)]),
    "hgb":    (lambda p: HistGradientBoostingRegressor(random_state=SEED, **p),
               list(ParameterGrid({"learning_rate":    [0.03, 0.1],
                                   "max_iter":         [100, 300],
                                   "max_leaf_nodes":   [7, 15],
                                   "min_samples_leaf": [20, 50]}))),
    "rf":     (lambda p: RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=4, **p),
               list(ParameterGrid({"min_samples_leaf": [5, 10, 20],
                                   "max_features":     [0.33, 0.66, 1.0]}))),
}
LINEAR_MODELS = ("linreg", "ridge")
TREE_MODELS   = ("hgb", "rf")


def variant_name(model: str, use_position: bool) -> str:
    return f"{model}+pos" if use_position else model


def design_matrix(df: pd.DataFrame, features: list[str], use_position: bool) -> pd.DataFrame:
    X = df[features].astype(float).copy()
    if use_position:
        for col in POSITION_DUMMIES:
            X[col] = (df["position"] == col.split("_")[1]).astype(float)
    return X


def build_model(model: str, params: dict, columns: list[str]):
    """Linear models standardize the numeric features (not the 0/1 dummies) so
    their coefficients are comparable; trees get raw features."""
    est = MODEL_SPECS[model][0](params)
    if model not in LINEAR_MODELS:
        return est
    numeric = [c for c in columns if c not in POSITION_DUMMIES]
    pre = ColumnTransformer([("scale", StandardScaler(), numeric)], remainder="passthrough",
                            verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("model", est)])


def tune_on_val(model: str, X_train, y_train, X_val, y_val):
    """Grid search scored on the validation split. Returns (fitted model, best
    params, best val RMSE, log of every config tried)."""
    best, log = None, []
    for params in MODEL_SPECS[model][1]:
        fitted = build_model(model, params, list(X_train.columns)).fit(X_train, y_train)
        score = rmse(y_val, fitted.predict(X_val))
        log.append({"params": params, "val_rmse": score})
        if best is None or score < best[2]:
            best = (fitted, params, score)
    return (*best, log)
