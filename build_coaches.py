"""Build the Coach Radar: managerial departure-risk model from real match data.

One row per (manager, club) stint END:
  features  = games in charge, PPG, last-10 PPG, GD/game, win rate, season
  label     = departed mid-season (next game at the club within 60 days has a
              new manager) vs left at a season boundary
Ongoing stints (no next game in data) are excluded from training and used for
the live radar.

  python build_coaches.py  ->  data/coach_radar_current.csv + model/coach_radar.joblib
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
import joblib

RAW = "data/raw"
DATA_END = pd.Timestamp("2026-06-28")
TOP = {"GB1": "Premier League", "ES1": "La Liga", "IT1": "Serie A", "L1": "Bundesliga",
       "FR1": "Ligue 1", "NL1": "Eredivisie", "PO1": "Primeira Liga", "BE1": "Belgium",
       "TR1": "Turkey", "SC1": "Scotland", "RU1": "Russia", "US1": "MLS"}

g = pd.read_csv(f"{RAW}/games.csv",
                usecols=["season", "date", "competition_type", "competition_id",
                         "home_club_id", "away_club_id", "home_club_name", "away_club_name",
                         "home_club_goals", "away_club_goals",
                         "home_club_manager_name", "away_club_manager_name"],
                parse_dates=["date"])
g = g[g["competition_type"] != "national_team_competition"]
g = g[(g["date"] >= "2012-07-01") & (g["date"] <= DATA_END)]
g = g.dropna(subset=["home_club_manager_name", "away_club_manager_name"])

rows = []
for side in ["home", "away"]:
    rows.append(pd.DataFrame({
        "season": g["season"], "date": g["date"],
        "club_id": g[f"{side}_club_id"], "club_name": g[f"{side}_club_name"],
        "comp_id": g["competition_id"],
        "manager": g[f"{side}_club_manager_name"].str.strip()
                    .str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii"),
        "gf": g[f"{side}_club_goals"],
        "ga": g[f"{'away' if side == 'home' else 'home'}_club_goals"],
    }))
m = pd.concat(rows).dropna().sort_values(["club_id", "date"]).reset_index(drop=True)
m["prev_mgr"] = m.groupby("club_id")["manager"].shift()
m["prev_season"] = m.groupby("club_id")["season"].shift()
m["new_stint"] = (m["manager"] != m["prev_mgr"]) | (m["season"] != m["prev_season"])
m["stint_id"] = m.groupby("club_id")["new_stint"].cumsum()
m["next_date"] = m.groupby("club_id")["date"].shift(-1)

print(f"{m['manager'].nunique():,} managers | {m.groupby(['club_id', 'stint_id']).ngroups:,} stints")

# one row per stint: stats over the whole stint + what happened next
ends = m.groupby(["club_id", "stint_id"]).tail(1).copy()
m["pts"] = np.where(m["gf"] > m["ga"], 3, np.where(m["gf"] == m["ga"], 1, 0))
stats = m.groupby(["club_id", "stint_id"]).agg(
    games=("date", "size"), ppg=("pts", "mean"), first_date=("date", "min"),
    gd_sum=("gf", "sum"), ga_sum=("ga", "sum"))
last10 = m.groupby(["club_id", "stint_id"]).tail(10).groupby(["club_id", "stint_id"])["pts"].mean().rename("ppg_last10")
w = m.assign(win=(m["gf"] > m["ga"]).astype(int)).groupby(["club_id", "stint_id"])["win"].mean().rename("win_rate")
ends = ends.merge(stats, left_on=["club_id", "stint_id"], right_index=True, how="left")
ends = ends.merge(last10, left_on=["club_id", "stint_id"], right_index=True, how="left")
ends = ends.merge(w, left_on=["club_id", "stint_id"], right_index=True, how="left")
ends["gd_per_game"] = (ends["gd_sum"] - ends["ga_sum"]) / ends["games"]
ends["gap_days"] = (ends["next_date"] - ends["date"]).dt.days

ends["league"] = ends["comp_id"].map(TOP).fillna("Other")
ends["ongoing"] = ends["next_date"].isna()
ends["departed"] = ((ends["gap_days"] <= 60)).astype(int)  # stint end followed immediately by a new manager
train = ends[(~ends["ongoing"]) & (ends["games"] >= 5) & (ends["season"] <= 2024)]
FEAT = ["games", "ppg", "ppg_last10", "gd_per_game", "win_rate", "season"]
X, y = train[FEAT], train["departed"]

clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.07, class_weight={0: 1, 1: 2}, random_state=42)
p = cross_val_predict(clf, X, y, cv=4, method="predict_proba")[:, 1]
auc = float(roc_auc_score(y, p))
print(f"coach model: {len(train):,} stints | mid-season departure rate {y.mean():.1%} | CV ROC-AUC {auc:.3f}")

clf_full = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.07,
                                          class_weight={0: 1, 1: 2}, random_state=42).fit(X, y)
Path("model").mkdir(exist_ok=True)
joblib.dump({"model": clf_full, "features": FEAT}, "model/coach_radar.joblib")

# full stint history for coach profiles
hist = ends.copy()
hist["stint_outcome"] = np.where(hist["ongoing"], "ongoing",
                          np.where(hist["departed"] == 1, "departed mid-season", "season-end exit"))
hist[["manager", "club_name", "league", "season", "games", "ppg", "ppg_last10",
      "gd_per_game", "date", "stint_outcome"]].rename(
      columns={"club_name": "club", "date": "stint_end"}).to_csv(
      "data/coach_stints_all.csv", index=False)

# live radar: current jobs (ongoing stints), one per manager (their most recent)
current = ends[ends["ongoing"] & (ends["date"] >= "2025-07-01") & (ends["games"] >= 8)]     .sort_values("date").drop_duplicates("manager", keep="last").copy()
current["p_depart"] = (clf_full.predict_proba(current[FEAT])[:, 1] * 100).round(0).astype(int)
current["club"] = current["club_name"]
out = current.sort_values("p_depart", ascending=False)[
    ["manager", "club", "league", "season", "games", "ppg", "ppg_last10", "gd_per_game", "date", "p_depart"]]
out = out.rename(columns={"date": "in_charge_since"})
out["ppg"] = out["ppg"].round(2)
out["ppg_last10"] = out["ppg_last10"].round(2)
out["gd_per_game"] = out["gd_per_game"].round(2)
out.to_csv("data/coach_radar_current.csv", index=False)
Path("data/coach_metrics.json").write_text(json.dumps({"auc": round(auc, 3), "n": int(len(train))}))
print(f"current-manager radar rows: {len(out):,}")
print(out.head(10).to_string(index=False))
