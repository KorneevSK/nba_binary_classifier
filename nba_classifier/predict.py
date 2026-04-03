"""CLI entry point for predicting NBA game outcomes."""

import argparse
import sys
from pathlib import Path

from .teams import resolve_team, list_teams
from .model import load_model, predict_matchup, get_feature_importance
from .feature_engineering import (
    build_team_features,
    build_matchup_features,
)


def predict_game(
    home_team_name: str,
    away_team_name: str,
    model_dir: str | Path | None = None,
    data: dict | None = None,
) -> dict:
    """Predict the outcome of a game between two teams.

    Args:
        home_team_name: Name/abbreviation of the home team.
        away_team_name: Name/abbreviation of the away team.
        model_dir: Directory containing the saved model.
        data: Optional dict with 'team_stats', 'team_advanced', 'game_logs' DataFrames.
              If not provided, fetches current season data from the API.

    Returns:
        Dict with prediction results.
    """
    home_team = resolve_team(home_team_name)
    away_team = resolve_team(away_team_name)

    model = load_model(model_dir)

    # Get current stats for feature computation
    if data is None:
        try:
            from .data_collection import collect_season_data
            data = collect_season_data()
        except Exception:
            from .sample_data import generate_all_data
            print("Warning: Could not fetch live data, using synthetic data.")
            data = generate_all_data(seasons=["2024-25"])

    team_features = build_team_features(data["team_stats"], data["team_advanced"])
    matchup_feats = build_matchup_features(
        home_team["id"],
        away_team["id"],
        team_features,
        data["game_logs"],
        season="2024-25",
    )

    if not matchup_feats:
        raise ValueError(
            f"Could not compute features for {home_team['full_name']} vs {away_team['full_name']}. "
            "Make sure both teams have data in the dataset."
        )

    result = predict_matchup(model, matchup_feats)
    result["home_team"] = home_team["full_name"]
    result["away_team"] = away_team["full_name"]
    result["predicted_winner"] = (
        home_team["full_name"] if result["home_win_prediction"]
        else away_team["full_name"]
    )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Predict NBA game winners using team and player stats.",
    )
    parser.add_argument("home_team", help="Home team name or abbreviation (e.g. 'Lakers', 'LAL')")
    parser.add_argument("away_team", help="Away team name or abbreviation (e.g. 'Celtics', 'BOS')")
    parser.add_argument("--model-dir", default=None, help="Directory with saved model")
    parser.add_argument("--list-teams", action="store_true", help="List all available teams")
    parser.add_argument(
        "--feature-importance", action="store_true", help="Show top feature importances"
    )

    args = parser.parse_args()

    if args.list_teams:
        print("Available NBA teams:")
        for team in list_teams():
            print(f"  {team}")
        return

    result = predict_game(args.home_team, args.away_team, args.model_dir)

    print(f"\n{'=' * 55}")
    print(f"  {result['home_team']} (home) vs {result['away_team']} (away)")
    print(f"{'=' * 55}")
    print(f"\n  Predicted winner: {result['predicted_winner']}")
    print(f"  Home win probability: {result['home_win_probability']:.1%}")
    print(f"  Away win probability: {result['away_win_probability']:.1%}")
    print()

    if args.feature_importance:
        model = load_model(args.model_dir)
        fi = get_feature_importance(model, top_n=15)
        print("Top feature importances:")
        for _, row in fi.iterrows():
            bar = "█" * int(row["importance"] * 100)
            print(f"  {row['feature']:>30s}  {row['importance']:.4f}  {bar}")
        print()


if __name__ == "__main__":
    main()
