"""Build features for the NBA game prediction model."""

import pandas as pd
import numpy as np

BASE_STAT_COLS = [
    "W_PCT", "FG_PCT", "FG3_PCT", "FT_PCT",
    "OREB", "DREB", "REB", "AST", "TOV", "STL", "BLK", "PTS", "PLUS_MINUS",
]
ADVANCED_STAT_COLS = [
    "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE", "PIE",
    "AST_PCT", "AST_TO", "OREB_PCT", "DREB_PCT", "REB_PCT",
    "EFG_PCT", "TS_PCT", "TM_TOV_PCT",
]
GAME_LOG_COLS = ["PTS", "REB", "AST", "STL", "BLK", "TOV", "FG_PCT", "FG3_PCT", "FT_PCT"]
ALL_STAT_COLS = BASE_STAT_COLS + ADVANCED_STAT_COLS


def build_team_features(team_stats: pd.DataFrame, team_advanced: pd.DataFrame) -> pd.DataFrame:
    """Build a feature vector per team by merging base and advanced season stats."""
    key_cols = ["TEAM_ID", "TEAM_NAME"]
    if "SEASON" in team_stats.columns:
        key_cols.append("SEASON")

    base_cols = [c for c in BASE_STAT_COLS if c in team_stats.columns]
    adv_cols = [c for c in ADVANCED_STAT_COLS if c in team_advanced.columns]

    base = team_stats[key_cols + base_cols].copy()
    adv = team_advanced[[c for c in key_cols if c in team_advanced.columns] + adv_cols].copy()
    merge_on = [c for c in key_cols if c in adv.columns]
    return base.merge(adv, on=merge_on, how="left")


def compute_rolling_form(game_logs: pd.DataFrame, team_id: int,
                         n_games: int = 10, season: str | None = None) -> dict[str, float]:
    """Compute rolling averages over the last N games for a team."""
    mask = game_logs["TEAM_ID"] == team_id
    if season is not None and "SEASON" in game_logs.columns:
        mask &= game_logs["SEASON"] == season

    team_logs = game_logs[mask].copy()
    team_logs["GAME_DATE"] = pd.to_datetime(team_logs["GAME_DATE"], format="mixed")
    recent = team_logs.sort_values("GAME_DATE", ascending=False).head(n_games)
    if len(recent) == 0:
        return {}

    result = {}
    for col in [c for c in GAME_LOG_COLS if c in recent.columns]:
        result[f"RECENT_{col}"] = recent[col].astype(float).mean()
    if "WL" in recent.columns:
        result["RECENT_WIN_PCT"] = (recent["WL"] == "W").mean()
    if "MATCHUP" in recent.columns:
        home = recent[recent["MATCHUP"].str.contains("vs.", na=False)]
        result["RECENT_HOME_WIN_PCT"] = (home["WL"] == "W").mean() if len(home) > 0 else 0.5
    return result


def build_matchup_features(home_team_id: int, away_team_id: int,
                           team_features: pd.DataFrame, game_logs: pd.DataFrame,
                           season: str | None = None, n_recent: int = 10) -> dict[str, float]:
    """Build feature vector for a single matchup (home vs away)."""
    home_mask = team_features["TEAM_ID"] == home_team_id
    away_mask = team_features["TEAM_ID"] == away_team_id
    if season is not None and "SEASON" in team_features.columns:
        home_mask &= team_features["SEASON"] == season
        away_mask &= team_features["SEASON"] == season

    home_stats = team_features[home_mask]
    away_stats = team_features[away_mask]
    if len(home_stats) == 0 or len(away_stats) == 0:
        return {}

    home_stats, away_stats = home_stats.iloc[0], away_stats.iloc[0]
    features = {}
    stat_cols = [c for c in ALL_STAT_COLS if c in team_features.columns]

    for col in stat_cols:
        if col in home_stats.index and col in away_stats.index:
            h = float(home_stats[col]) if pd.notna(home_stats[col]) else 0.0
            a = float(away_stats[col]) if pd.notna(away_stats[col]) else 0.0
            features[f"DIFF_{col}"] = h - a
            features[f"HOME_{col}"] = h
            features[f"AWAY_{col}"] = a

    home_form = compute_rolling_form(game_logs, home_team_id, n_recent, season)
    away_form = compute_rolling_form(game_logs, away_team_id, n_recent, season)
    for key in home_form:
        features[f"HOME_{key}"] = home_form[key]
    for key in away_form:
        features[f"AWAY_{key}"] = away_form[key]
    for key in home_form:
        if key in away_form:
            features[f"DIFF_{key}"] = home_form[key] - away_form[key]
    return features


def build_training_dataset(team_stats: pd.DataFrame, team_advanced: pd.DataFrame,
                           game_logs: pd.DataFrame) -> pd.DataFrame:
    """Build training dataset from season data. Label: 1 if home team won."""
    team_features = build_team_features(team_stats, team_advanced)
    games = game_logs.copy()

    home_mask = games["MATCHUP"].str.contains("vs.", na=False)
    home_games, away_games = games[home_mask].copy(), games[~home_mask].copy()

    merged = home_games.merge(
        away_games[["GAME_ID", "TEAM_ID"]], on="GAME_ID", suffixes=("_home", "_away"),
    ).rename(columns={"TEAM_ID_home": "HOME_TEAM_ID", "TEAM_ID_away": "AWAY_TEAM_ID"})
    merged = merged.drop_duplicates(subset=["GAME_ID"])

    stat_cols = [c for c in ALL_STAT_COLS if c in team_features.columns]
    key_cols = ["TEAM_ID"] + (["SEASON"] if "SEASON" in team_features.columns else [])
    tf = team_features[key_cols + stat_cols].copy()

    home_tf = tf.rename(columns={c: f"HOME_{c}" for c in stat_cols})
    home_tf = home_tf.rename(columns={"TEAM_ID": "HOME_TEAM_ID"})
    away_tf = tf.rename(columns={c: f"AWAY_{c}" for c in stat_cols})
    away_tf = away_tf.rename(columns={"TEAM_ID": "AWAY_TEAM_ID"})

    merge_on_h = ["HOME_TEAM_ID"] + (["SEASON"] if "SEASON" in tf.columns and "SEASON" in merged.columns else [])
    merge_on_a = ["AWAY_TEAM_ID"] + (["SEASON"] if "SEASON" in tf.columns and "SEASON" in merged.columns else [])

    result = merged.merge(home_tf, on=merge_on_h, how="left")
    result = result.merge(away_tf, on=merge_on_a, how="left")

    for col in stat_cols:
        if f"HOME_{col}" in result.columns and f"AWAY_{col}" in result.columns:
            result[f"DIFF_{col}"] = result[f"HOME_{col}"] - result[f"AWAY_{col}"]

    result["HOME_WIN"] = (result["WL"] == "W").astype(int)

    feature_cols = [f"{p}_{c}" for p in ("HOME", "AWAY", "DIFF") for c in stat_cols]
    meta_cols = ["HOME_WIN", "GAME_ID", "HOME_TEAM_ID", "AWAY_TEAM_ID"]
    if "SEASON" in result.columns:
        meta_cols.append("SEASON")
    keep = [c for c in feature_cols + meta_cols if c in result.columns]
    return result[keep].dropna(subset=feature_cols, how="all")
