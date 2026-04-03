# NBA Binary Classifier

Predict NBA game winners using team and player statistics with an XGBoost binary classifier.

## Features

- **Team season stats**: Win%, FG%, 3PT%, rebounds, assists, turnovers, steals, blocks, points, plus/minus
- **Advanced stats**: Offensive/Defensive/Net rating, pace, PIE, eFG%, TS%, AST/TO ratio, rebound %
- **Differential features**: Home - Away stat differences capture relative team strength
- **Rolling form**: Recent game performance (last 10 games) for prediction-time context

## Setup

```bash
pip install pandas numpy scikit-learn xgboost nba-api matplotlib requests beautifulsoup4
```

## Usage

### Train the model

```bash
# Train with synthetic data (works offline)
python train.py

# Train with live NBA API data
python train.py --live

# Specify seasons
python train.py --live --seasons 2022-23 2023-24 2024-25
```

### Predict a game

```bash
# Use team names, nicknames, or abbreviations
python -m nba_classifier.predict Lakers Celtics
python -m nba_classifier.predict "Golden State Warriors" "Brooklyn Nets"
python -m nba_classifier.predict OKC MIA

# Show feature importances
python -m nba_classifier.predict Lakers Celtics --feature-importance
```

The first argument is the **home** team, the second is the **away** team.

### Use as a library

```python
from nba_classifier.predict import predict_game

result = predict_game("Lakers", "Celtics")
print(result["predicted_winner"])       # e.g. "Los Angeles Lakers"
print(result["home_win_probability"])   # e.g. 0.65
```

## Project Structure

```
nba_classifier/
  __init__.py
  __main__.py              # CLI entry (python -m nba_classifier.predict)
  teams.py                 # Team name resolution
  data_collection.py       # Fetch data from nba_api
  sample_data.py           # Generate synthetic data for offline training
  feature_engineering.py   # Build features from raw stats
  model.py                 # Train, save, load, predict with XGBoost
  predict.py               # High-level prediction interface + CLI
train.py                   # Training script
models/                    # Saved model artifacts
```

## How It Works

1. **Data collection**: Fetches team per-game stats, advanced stats, and game logs from the NBA API (or generates synthetic data offline)
2. **Feature engineering**: For each game, builds 78 features:
   - Home team season stats (26 features)
   - Away team season stats (26 features)
   - Differential features: home - away (26 features)
3. **Model**: XGBoost binary classifier predicts P(home team wins)
4. **Prediction**: Resolves team names, loads the model, computes features for the matchup, and outputs win probabilities
