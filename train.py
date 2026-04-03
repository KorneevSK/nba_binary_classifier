"""Train the NBA game prediction model.

Usage:
    python train.py                 # Train with synthetic data (offline)
    python train.py --live          # Train with live data from nba_api
    python train.py --seasons 2023-24 2024-25   # Specific seasons
"""

import argparse
import sys

from nba_classifier.feature_engineering import build_training_dataset
from nba_classifier.model import (
    train_model,
    save_model,
    get_feature_importance,
)


def main():
    parser = argparse.ArgumentParser(description="Train the NBA game prediction model.")
    parser.add_argument("--live", action="store_true", help="Fetch live data from NBA API")
    parser.add_argument(
        "--seasons", nargs="+", default=None,
        help="Seasons to use (e.g. 2023-24 2024-25)",
    )
    parser.add_argument("--model-dir", default=None, help="Directory to save the model")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set fraction")
    args = parser.parse_args()

    # Collect data
    if args.live:
        from nba_classifier.data_collection import collect_multi_season_data
        print("Fetching live data from NBA API...")
        data = collect_multi_season_data(args.seasons)
    else:
        from nba_classifier.sample_data import generate_all_data
        print("Generating synthetic training data...")
        data = generate_all_data(args.seasons)

    print(f"  Team stats: {len(data['team_stats'])} rows")
    print(f"  Advanced stats: {len(data['team_advanced'])} rows")
    print(f"  Game logs: {len(data['game_logs'])} rows")

    # Build training dataset
    print("\nBuilding training features...")
    train_df = build_training_dataset(
        data["team_stats"],
        data["team_advanced"],
        data["game_logs"],
    )
    print(f"  Training samples: {len(train_df)}")
    print(f"  Features per sample: {len([c for c in train_df.columns if c not in {'HOME_WIN', 'GAME_ID', 'HOME_TEAM_ID', 'AWAY_TEAM_ID', 'SEASON'}])}")
    print(f"  Home win rate: {train_df['HOME_WIN'].mean():.1%}")

    # Train model
    print("\nTraining XGBoost model...")
    model, metrics = train_model(train_df, test_size=args.test_size)

    print(f"\n{'=' * 45}")
    print(f"  Model Performance")
    print(f"{'=' * 45}")
    print(f"  Test accuracy:  {metrics['accuracy']:.3f}")
    print(f"  ROC AUC:        {metrics['roc_auc']:.3f}")
    print(f"  CV accuracy:    {metrics['cv_accuracy_mean']:.3f} ± {metrics['cv_accuracy_std']:.3f}")
    print(f"  Train samples:  {metrics['train_size']}")
    print(f"  Test samples:   {metrics['test_size']}")

    # Feature importance
    print(f"\nTop 15 Feature Importances:")
    fi = get_feature_importance(model, top_n=15)
    for _, row in fi.iterrows():
        bar = "█" * int(row["importance"] * 100)
        print(f"  {row['feature']:>30s}  {row['importance']:.4f}  {bar}")

    # Save model
    model_path = save_model(model, args.model_dir)
    print(f"\nModel saved to: {model_path}")
    print("Run predictions with: python -m nba_classifier.predict <home_team> <away_team>")


if __name__ == "__main__":
    main()
