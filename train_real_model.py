"""Train transfer-prediction models on REAL Transfermarkt player-seasons (56k rows).

  1. Classifier: paid transfer in the window after the season?  (HistGradientBoosting)
  2. Regressor:  actual transfer fee in EUR millions (trained on log-fee)

Run:  python train_real_model.py
Outputs: model/real_transfer_classifier.joblib, model/real_fee_regressor.joblib
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

FEATURES = [
    "age", "apps", "minutes", "goals", "assists", "goals_per90", "assists_per90",
    "mins_per_app", "cards", "reds", "cards_per90", "longest_gap_days", "gaps_over_21d", "availability",
    "int_apps", "int_goals", "euro_apps",
    "n_clubs_season", "club_tenure_seasons", "changed_club_prev",
    "prev_transferred", "minutes_delta", "avail_delta", "mv_peak_diff", "seasons_seen",
    "club_ppg", "club_gd_pg", "club_mgrs", "club_table_pos", "club_sell_rate_prev",
    "log_mv", "mv_trend_12m", "mv_trend_6m", "mv_vs_club", "mv_vs_league",
    "height_cm", "position", "sub_position", "foot", "league", "season",
]
CATS = ["position", "sub_position", "foot", "league"]

def make_classifier():
    return HistGradientBoostingClassifier(
        max_iter=500, learning_rate=0.025, max_leaf_nodes=20,
        min_samples_leaf=100, l2_regularization=10.0, random_state=42,
    )

def make_regressor():
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=20,
        min_samples_leaf=20, l2_regularization=2.0, random_state=42,
    )

def prep(df):
    X = df[[f for f in FEATURES if f not in ("log_mv", "season", "height_cm")]].copy()
    X["log_mv"] = np.log1p(df["market_value_eur"])
    X["season"] = df["season"].astype(float)
    X["height_cm"] = df["height_cm"].astype(float)
    X = X[FEATURES]
    for c in CATS:
        X[c] = X[c].astype(object).astype("category")
    return X

def main():
    df = pd.read_csv("data/real_players.csv")
    X = prep(df)
    Path("model").mkdir(exist_ok=True)
    # train on completed seasons only; the in-progress season is scored but never trained on
    train_mask = df["season"] <= 2024
    df, X = df[train_mask].reset_index(drop=True), X[train_mask].reset_index(drop=True)

    # ---- classifier (player-grouped 4-fold CV so the same player never spans train & val) ----
    gkf = GroupKFold(n_splits=4)
    p = cross_val_predict(make_classifier(), X, df["transferred"], cv=gkf, groups=df["player_id"], method="predict_proba")[:, 1]
    print("=== Will he transfer? (real data, 4-fold GroupKFold by player) ===")
    print(f"ROC-AUC: {roc_auc_score(df['transferred'], p):.3f} | PR-AUC: {average_precision_score(df['transferred'], p):.3f} | Brier: {brier_score_loss(df['transferred'], p):.3f}")
    tr_time = df["season"] <= 2022
    m_time = make_classifier().fit(X[tr_time], df.loc[tr_time, "transferred"])
    p_time = m_time.predict_proba(X[~tr_time])[:, 1]
    print(f"Time-split holdout (2023-2024): ROC-AUC {roc_auc_score(df.loc[~tr_time, 'transferred'], p_time):.3f} | PR-AUC {average_precision_score(df.loc[~tr_time, 'transferred'], p_time):.3f}")
    top = df.assign(p=p).nlargest(5, "p")[["name", "season", "age", "market_value_eur", "p"]]
    print("Highest transfer risk:\n", top.to_string(index=False))
    clf_full = make_classifier()
    clf_full.fit(X, df["transferred"])
    joblib.dump({"model": clf_full, "features": FEATURES, "cats": CATS}, "model/real_transfer_classifier.joblib")

    # ---- fee regressor (log target) ----
    moved = df["transferred"] == 1
    Xm, ym = X[moved].reset_index(drop=True), np.log1p(df.loc[moved, "fee_millions"].reset_index(drop=True))
    pred_fee = np.expm1(cross_val_predict(make_regressor(), Xm, ym, cv=gkf, groups=df.loc[moved, "player_id"]))
    real = df.loc[moved, "fee_millions"]
    print("\n=== Fee prediction (4-fold GroupKFold, real fees) ===")
    print(f"MAE: EUR {mean_absolute_error(real, pred_fee):.1f}M | R2(log): {r2_score(ym, np.log1p(pred_fee)):.3f}")
    reg_full = make_regressor()
    reg_full.fit(Xm, ym)
    joblib.dump({"model": reg_full, "features": FEATURES, "cats": CATS}, "model/real_fee_regressor.joblib")

    # ---- what drives the prediction ----
    print("\nPermutation importance (classifier, time holdout 2023-2024):")
    imp = permutation_importance(m_time, X[~tr_time], df.loc[~tr_time, "transferred"], n_repeats=3, random_state=42, scoring="roc_auc", n_jobs=-1)
    s = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
    print(s.head(15).round(4).to_string())

    import json
    Path("model").joinpath("real_feature_importance.json").write_text(json.dumps({k: round(float(v), 5) for k, v in s.items()}))
    Path("model").joinpath("real_metrics.json").write_text(json.dumps({
        "roc_auc": round(float(roc_auc_score(df['transferred'], p)), 3),
        "pr_auc": round(float(average_precision_score(df['transferred'], p)), 3),
        "brier": round(float(brier_score_loss(df['transferred'], p)), 3),
        "fee_mae": round(float(mean_absolute_error(real, pred_fee)), 1),
        "fee_r2": round(float(r2_score(ym, np.log1p(pred_fee))), 3),
        "n_rows": int(len(df)),
        "n_transfers": int(df['transferred'].sum()),
    }))
    print("Saved metrics + importance to model/")

if __name__ == "__main__":
    main()
