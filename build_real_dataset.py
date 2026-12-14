"""Build a real-player transfer dataset from Transfermarkt data (player-scores).

Inputs (data/raw/): players.csv, appearances.csv, transfers.csv, player_valuations.csv, games.csv
Output (data/real_players.csv): one row per player-season with

  performance : appearances, minutes, goals, assists, goals/90, assists/90, cards
  age         : age at season end
  injury proxy: longest gap between appearances (days), number of 21+ day gaps,
                availability = apps / club games that season
  context     : league, position, foot, height, market value + 12m trend
  label       : transferred (paid transfer in the summer+winter window after the season)
  target      : real transfer fee in EUR (for moved players)

Run:  python build_real_dataset.py
"""
import numpy as np
import pandas as pd

RAW = "data/raw"

# ---------------------------------------------------------------- appearances
print("Loading appearances...")
apps = pd.read_csv(
    f"{RAW}/appearances.csv",
    usecols=["player_id", "date", "player_club_id", "competition_id",
             "goals", "assists", "yellow_cards", "red_cards", "minutes_played"],
    dtype={"player_id": "int32", "player_club_id": "int32", "competition_id": "category",
           "goals": "int16", "assists": "int16", "yellow_cards": "int16",
           "red_cards": "int16", "minutes_played": "int16"},
    parse_dates=["date"],
)
apps["season"] = np.where(apps["date"].dt.month >= 7, apps["date"].dt.year, apps["date"].dt.year - 1)

# competition typing: club comps, national-team comps, international club cups
_g0 = pd.read_csv(f"{RAW}/games.csv", usecols=["competition_id", "competition_type"])
_type = dict(zip(_g0["competition_id"], _g0["competition_type"]))
club_comps = {c for c, t in _type.items() if t != "national_team_competition"}
national_comps = {c for c, t in _type.items() if t == "national_team_competition"}
euro_cup_comps = {c for c, t in _type.items() if t == "international_cup"}
del _g0

# achievements-adjacent features: national-team + European cup appearances that season
_int_mask = apps["competition_id"].isin(national_comps)
_int = apps[_int_mask].groupby(["player_id", "season"]).agg(
    int_apps=("minutes_played", "size"), int_goals=("goals", "sum")).reset_index()
_euro = apps[apps["competition_id"].isin(euro_cup_comps)].groupby(["player_id", "season"]).agg(
    euro_apps=("minutes_played", "size")).reset_index()

# keep club competitions only (drop national-team fixtures) for club performance
apps = apps[apps["competition_id"].isin(club_comps)]

print("Aggregating per player-season...")
g = apps.groupby(["player_id", "season"])
perf = g.agg(
    apps=("minutes_played", "size"),
    minutes=("minutes_played", "sum"),
    goals=("goals", "sum"),
    assists=("assists", "sum"),
    cards=("yellow_cards", "sum"),
    reds=("red_cards", "sum"),
    first_app=("date", "min"),
    last_app=("date", "max"),
    club_id=("player_club_id", lambda s: s.mode().iat[0]),
    n_clubs_season=("player_club_id", "nunique"),
    league=("competition_id", lambda s: s.mode().iat[0]),
).reset_index()

# injury proxies: gaps between consecutive appearances within a season
print("Computing appearance gaps (injury proxy)...")
gap_stats = {}
for (pid, season), d in apps.groupby(["player_id", "season"]):
    dates = np.sort(d["date"].values)
    if len(dates) > 1:
        gaps = np.diff(dates).astype("timedelta64[D]").astype(int)
        gap_stats[(pid, season)] = (gaps.max(), int((gaps > 21).sum()))
    else:
        gap_stats[(pid, season)] = (0, 0)
perf["longest_gap_days"] = perf.set_index(["player_id", "season"]).index.map(
    lambda k: gap_stats[k][0]).values
perf["gaps_over_21d"] = perf.set_index(["player_id", "season"]).index.map(
    lambda k: gap_stats[k][1]).values
del apps

# ---------------------------------------------------------------- club games & context
print("Loading games for availability & club context...")
games = pd.read_csv(f"{RAW}/games.csv",
                    usecols=["season", "date", "home_club_id", "away_club_id",
                             "home_club_goals", "away_club_goals",
                             "home_club_position", "away_club_position",
                             "home_club_manager_name", "away_club_manager_name",
                             "competition_type"],
                    parse_dates=["date"])
games = games[games["competition_type"] != "national_team_competition"]
home = games.groupby(["season", "home_club_id"]).size().reset_index(name="n")
away = games.groupby(["season", "away_club_id"]).size().reset_index(name="n")
home.columns = ["season", "club_id", "n"]
away.columns = ["season", "club_id", "n"]
club_games = pd.concat([home, away], ignore_index=True)
club_games = club_games.groupby(["season", "club_id"], as_index=False)["n"].sum()
club_games.columns = ["season", "club_id", "club_games"]

scored = games.dropna(subset=["home_club_goals", "away_club_goals"])
hg = pd.DataFrame({
    "season": scored["season"], "club_id": scored["home_club_id"], "date": scored["date"],
    "gf": scored["home_club_goals"], "ga": scored["away_club_goals"],
    "pos": scored["home_club_position"], "mgr": scored["home_club_manager_name"],
})
ag = pd.DataFrame({
    "season": scored["season"], "club_id": scored["away_club_id"], "date": scored["date"],
    "gf": scored["away_club_goals"], "ga": scored["home_club_goals"],
    "pos": scored["away_club_position"], "mgr": scored["away_club_manager_name"],
})
cg = pd.concat([hg, ag], ignore_index=True).sort_values("date")
cg["pts"] = np.where(cg["gf"] > cg["ga"], 3, np.where(cg["gf"] == cg["ga"], 1, 0))
cg["gd"] = cg["gf"] - cg["ga"]
club_ctx = cg.groupby(["season", "club_id"], as_index=False).agg(
    club_ppg=("pts", "mean"),
    club_gd_pg=("gd", "mean"),
    club_mgrs=("mgr", lambda s: max(0, s.dropna().nunique() - 1)),
    club_table_pos=("pos", "last"),
)
del games, scored, hg, ag, cg

perf = perf.merge(club_games, on=["season", "club_id"], how="left")
perf = perf.merge(club_ctx, on=["season", "club_id"], how="left")
perf["club_games"] = perf["club_games"].fillna(20).clip(15, 70)
perf["availability"] = (perf["apps"] / perf["club_games"]).clip(0, 1.15).round(3)
perf["club_ppg"] = perf["club_ppg"].round(3)
perf["club_gd_pg"] = perf["club_gd_pg"].round(3)
perf = perf.merge(_int, on=["player_id", "season"], how="left")
perf = perf.merge(_euro, on=["player_id", "season"], how="left")
perf["int_apps"] = perf["int_apps"].fillna(0).astype(int)
perf["int_goals"] = perf["int_goals"].fillna(0).astype(int)
perf["euro_apps"] = perf["euro_apps"].fillna(0).astype(int)

# ---------------------------------------------------------------- valuations
print("Loading valuations...")
vals = pd.read_csv(f"{RAW}/player_valuations.csv",
                   usecols=["player_id", "date", "market_value_in_eur"],
                   dtype={"player_id": "int32"}, parse_dates=["date"])
vals = vals[vals["market_value_in_eur"] > 0].sort_values("date")

def value_asof(season_end):
    v = vals[vals["date"] <= season_end]
    return v.groupby("player_id")["market_value_in_eur"].last()

mv_now = value_asof(pd.Timestamp("2030-01-01"))  # last known valuation
for y in range(2012, 2027):
    end = pd.Timestamp(f"{y+1}-06-30")
    yr = end.year
    key = perf["season"] == yr - 1
    perf.loc[key, "mv_eur"] = perf.loc[key, "player_id"].map(value_asof(end))
    perf.loc[key, "mv_prev_eur"] = perf.loc[key, "player_id"].map(value_asof(end - pd.Timedelta(days=365)))
    perf.loc[key, "mv_6m_eur"] = perf.loc[key, "player_id"].map(value_asof(pd.Timestamp(f"{yr}-01-01")))
perf["mv_trend_12m"] = np.log1p(perf["mv_eur"]) - np.log1p(perf["mv_prev_eur"])
perf["mv_trend_6m"] = np.log1p(perf["mv_eur"]) - np.log1p(perf["mv_6m_eur"])

# ---------------------------------------------------------------- transfers
print("Loading transfers...")
tr = pd.read_csv(f"{RAW}/transfers.csv",
                 usecols=["player_id", "transfer_date", "transfer_fee", "transfer_season"],
                 dtype={"player_id": "int32", "transfer_fee": "float64"}, parse_dates=["transfer_date"])
tr = tr[tr["from_club_id"] != tr["to_club_id"]] if "from_club_id" in tr.columns else tr
tr = tr[(tr["transfer_date"] >= "2013-01-01") & (tr["transfer_date"] <= "2027-02-28")]

# window after season end: 1 June (Y+1) -> 28 Feb (Y+2)
tr["season"] = np.where(tr["transfer_date"].dt.month >= 7, tr["transfer_date"].dt.year - 1,
                        tr["transfer_date"].dt.year - 2)
# keep only moves inside Jun 1 (Y+1) .. Feb 28 (Y+2) relative to season Y
tr = tr[((tr["transfer_date"].dt.month >= 6) & (tr["transfer_date"].dt.year == tr["season"] + 1)) |
        ((tr["transfer_date"].dt.month <= 2) & (tr["transfer_date"].dt.year == tr["season"] + 2))]
agg = tr.groupby(["player_id", "season"]).agg(transferred=("transfer_fee", "size"),
                                             fee_millions=("transfer_fee", "max"))
agg["transferred"] = (agg["fee_millions"] > 0).astype(int)   # paid moves only
agg["fee_millions"] = (agg["fee_millions"] / 1e6).round(2)
perf = perf.merge(agg, on=["player_id", "season"], how="left")
perf["transferred"] = perf["transferred"].fillna(0).astype(int)
perf["fee_millions"] = perf["fee_millions"].fillna(np.nan)

# ---------------------------------------------------------------- player info
print("Merging player info...")
players = pd.read_csv(f"{RAW}/players.csv",
                      usecols=["player_id", "name", "position", "foot", "height_in_cm",
                               "date_of_birth", "sub_position"],
                      dtype={"player_id": "int32"}, parse_dates=["date_of_birth"])
perf = perf.merge(players, on="player_id", how="left")
perf["age"] = ((pd.to_datetime(perf["season"] + 1, format="%Y")
                + pd.offsets.DateOffset(months=5, days=29)
                - perf["date_of_birth"]).dt.days / 365.25).round(1)

# league bucket (top leagues only, rest -> other)
TOP = {"GB1": "Premier League", "ES1": "La Liga", "IT1": "Serie A", "L1": "Bundesliga",
       "FR1": "Ligue 1", "NL1": "Eredivisie", "PO1": "Primeira Liga", "BE1": "Belgium",
       "TR1": "Turkey", "SC1": "Scotland", "RU1": "Russia", "US1": "MLS"}
perf["league"] = perf["league"].astype(str).map(TOP).fillna("Other")
perf["goals_per90"] = (perf["goals"] / perf["minutes"] * 90).round(3)
perf["assists_per90"] = (perf["assists"] / perf["minutes"] * 90).round(3)
perf["mins_per_app"] = (perf["minutes"] / perf["apps"]).round(1)
perf["cards_per90"] = ((perf["cards"] + 2 * perf["reds"]) / perf["minutes"] * 90).round(3)

# ---------------------------------------------------------------- filter + trajectory + save
df = perf[(perf["apps"] >= 10) & (perf["minutes"] >= 450) &
          (perf["season"].between(2013, 2025)) & perf["mv_eur"].notna() &
          perf["position"].notna()].sort_values(["player_id", "season"]).reset_index(drop=True)

_lmv = np.log1p(df["mv_eur"])
df["_lmv"] = _lmv
df["mv_vs_club"] = (_lmv - df.groupby(["season", "club_id"])["_lmv"].transform("median")).round(4)
df["mv_vs_league"] = (_lmv - df.groupby(["season", "league"])["_lmv"].transform("median")).round(4)

# club tenure & trajectory strictly from prior/current seasons (no future leakage)
_streak = np.ones(len(df), dtype=int)
_prev_pid = _prev_club = _prev_s = None
_cur = 1
for _i, (_pid, _cid, _s) in enumerate(zip(df["player_id"], df["club_id"], df["season"])):
    _cur = _cur + 1 if (_pid == _prev_pid and _cid == _prev_club and _s == _prev_s + 1) else 1
    _streak[_i] = _cur
    _prev_pid, _prev_club, _prev_s = _pid, _cid, _s
df["club_tenure_seasons"] = _streak
df["changed_club_prev"] = ((df["player_id"] == df["player_id"].shift(1)) &
                           (df["club_id"] != df["club_id"].shift(1))).astype(int)

_gpid = df.groupby("player_id")
df["prev_transferred"] = _gpid["transferred"].shift(1).fillna(0).astype(int)
df["minutes_delta"] = df["minutes"] - _gpid["minutes"].shift(1)
df["avail_delta"] = (df["availability"] - _gpid["availability"].shift(1)).round(3)
df["mv_peak_diff"] = (_lmv - _gpid["_lmv"].cummax()).round(4)
df["seasons_seen"] = _gpid.cumcount() + 1

# Bayesian-smoothed club outgoing paid-transfer rate from strictly prior seasons (< t)
_cs = df.groupby(["club_id", "season"], as_index=False).agg(n=("transferred", "size"), m=("transferred", "sum"))
_cs = _cs.sort_values(["club_id", "season"])
_cs["cum_n"] = _cs.groupby("club_id")["n"].cumsum() - _cs["n"]
_cs["cum_m"] = _cs.groupby("club_id")["m"].cumsum() - _cs["m"]
_cs["club_sell_rate_prev"] = ((_cs["cum_m"] + 2.0) / (_cs["cum_n"] + 20.0)).round(4)
df = df.merge(_cs[["club_id", "season", "club_sell_rate_prev"]], on=["club_id", "season"], how="left")

df = df[["player_id", "name", "season", "position", "sub_position", "foot", "height_in_cm",
         "age", "league", "apps", "minutes", "goals", "assists", "goals_per90", "assists_per90",
         "mins_per_app", "cards", "reds", "cards_per90", "longest_gap_days", "gaps_over_21d", "availability",
         "int_apps", "int_goals", "euro_apps",
         "n_clubs_season", "club_tenure_seasons", "changed_club_prev",
         "prev_transferred", "minutes_delta", "avail_delta", "mv_peak_diff", "seasons_seen",
         "club_ppg", "club_gd_pg", "club_mgrs", "club_table_pos", "club_sell_rate_prev",
         "mv_eur", "mv_trend_12m", "mv_trend_6m", "mv_vs_club", "mv_vs_league",
         "transferred", "fee_millions"]]
df = df.rename(columns={"height_in_cm": "height_cm", "mv_eur": "market_value_eur"})
df.to_csv("data/real_players.csv", index=False)

print(f"\nSaved {len(df):,} player-seasons -> data/real_players.csv")
print(f"Paid-transfer rate: {df['transferred'].mean():.1%}")
moved = df[df.transferred == 1]
print(f"Fees: median EUR {moved.fee_millions.median():.1f}M | p90 EUR {moved.fee_millions.quantile(0.9):.1f}M | max EUR {moved.fee_millions.max():.1f}M")
print(df.sample(5, random_state=1).to_string(index=False))
