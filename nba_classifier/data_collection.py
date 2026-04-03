"""Fetch team and player stats from the NBA API."""

import time
import pandas as pd
from nba_api.stats.endpoints import (
    LeagueDashTeamStats,
    LeagueGameLog,
    TeamGameLog,
    CommonTeamRoster,
    PlayerDashboardByGeneralSplits,
)
from nba_api.stats.static import teams


# Delay between API calls to avoid rate limiting
API_DELAY = 0.6


def _delay():
    time.sleep(API_DELAY)


def get_team_season_stats(season: str = "2024-25") -> pd.DataFrame:
    """Fetch per-game team stats for a season.

    Returns DataFrame with one row per team containing:
    W, L, W_PCT, FG_PCT, FG3_PCT, FT_PCT, REB, AST, TOV, STL, BLK, PTS, PLUS_MINUS, etc.
    """
    stats = LeagueDashTeamStats(
        season=season,
        per_mode_detailed="PerGame",
    )
    df = stats.get_data_frames()[0]
    _delay()
    return df


def get_team_advanced_stats(season: str = "2024-25") -> pd.DataFrame:
    """Fetch advanced team stats (OFF_RATING, DEF_RATING, NET_RATING, PACE, etc.)."""
    stats = LeagueDashTeamStats(
        season=season,
        per_mode_detailed="PerGame",
        measure_type_detailed_defense="Advanced",
    )
    df = stats.get_data_frames()[0]
    _delay()
    return df


def get_game_logs(season: str = "2024-25") -> pd.DataFrame:
    """Fetch all game logs for a season (one row per team per game).

    Returns DataFrame with TEAM_ID, GAME_ID, GAME_DATE, MATCHUP, WL, PTS, etc.
    """
    logs = LeagueGameLog(season=season, season_type_all_star="Regular Season")
    df = logs.get_data_frames()[0]
    _delay()
    return df


def get_team_game_log(team_id: int, season: str = "2024-25") -> pd.DataFrame:
    """Fetch game log for a specific team."""
    logs = TeamGameLog(team_id=team_id, season=season)
    df = logs.get_data_frames()[0]
    _delay()
    return df


def get_roster(team_id: int, season: str = "2024-25") -> pd.DataFrame:
    """Fetch current roster for a team."""
    roster = CommonTeamRoster(team_id=team_id, season=season)
    df = roster.get_data_frames()[0]
    _delay()
    return df


def get_player_season_stats(player_id: int, season: str = "2024-25") -> pd.DataFrame:
    """Fetch per-game stats for a player."""
    stats = PlayerDashboardByGeneralSplits(
        player_id=player_id,
        season=season,
        per_mode_detailed="PerGame",
    )
    df = stats.get_data_frames()[0]  # OverallPlayerDashboard
    _delay()
    return df


def collect_season_data(season: str = "2024-25") -> dict[str, pd.DataFrame]:
    """Collect all data needed for training from a single season.

    Returns dict with keys:
      - team_stats: per-game team stats
      - team_advanced: advanced team stats
      - game_logs: all game logs
    """
    print(f"Fetching team stats for {season}...")
    team_stats = get_team_season_stats(season)

    print(f"Fetching advanced stats for {season}...")
    team_advanced = get_team_advanced_stats(season)

    print(f"Fetching game logs for {season}...")
    game_logs = get_game_logs(season)

    return {
        "team_stats": team_stats,
        "team_advanced": team_advanced,
        "game_logs": game_logs,
    }


def collect_multi_season_data(
    seasons: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Collect data across multiple seasons.

    Default seasons: last 5 completed seasons.
    """
    if seasons is None:
        seasons = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]

    all_team_stats = []
    all_advanced = []
    all_game_logs = []

    for season in seasons:
        data = collect_season_data(season)
        data["team_stats"]["SEASON"] = season
        data["team_advanced"]["SEASON"] = season
        data["game_logs"]["SEASON"] = season

        all_team_stats.append(data["team_stats"])
        all_advanced.append(data["team_advanced"])
        all_game_logs.append(data["game_logs"])

    return {
        "team_stats": pd.concat(all_team_stats, ignore_index=True),
        "team_advanced": pd.concat(all_advanced, ignore_index=True),
        "game_logs": pd.concat(all_game_logs, ignore_index=True),
    }
