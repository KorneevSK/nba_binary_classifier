"""XGBoost model for NBA game prediction."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier


DEFAULT_MODEL_DIR = Path(__file__).parent.parent / "models"

# Columns that are metadata, not features
META_COLS = {"HOME_WIN", "GAME_ID", "HOME_TEAM_ID", "AWAY_TEAM_ID", "SEASON"}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Get feature column names from a training DataFrame."""
    return [c for c in df.columns if c not in META_COLS]


def train_model(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    **xgb_params,
) -> tuple[XGBClassifier, dict]:
    """Train an XGBoost classifier on matchup features.

    Args:
        df: Training DataFrame from build_training_dataset.
        test_size: Fraction held out for evaluation.
        random_state: Random seed.
        **xgb_params: Override XGBoost hyperparameters.

    Returns:
        (model, metrics) tuple.
    """
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].astype(float)
    y = df["HOME_WIN"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )

    params = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "eval_metric": "logloss",
        "random_state": random_state,
    }
    params.update(xgb_params)

    model = XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Evaluate
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "n_features": len(feature_cols),
    }

    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    metrics["cv_accuracy_mean"] = cv_scores.mean()
    metrics["cv_accuracy_std"] = cv_scores.std()

    # Store feature columns on the model for later use
    model._feature_names = feature_cols

    return model, metrics


def save_model(
    model: XGBClassifier,
    model_dir: str | Path | None = None,
    name: str = "nba_classifier",
) -> Path:
    """Save model and feature names to disk."""
    model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{name}.json"
    model.save_model(str(model_path))

    # Save feature names
    meta_path = model_dir / f"{name}_meta.json"
    meta = {
        "feature_names": list(model._feature_names),
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Model saved to {model_path}")
    return model_path


def load_model(
    model_dir: str | Path | None = None,
    name: str = "nba_classifier",
) -> XGBClassifier:
    """Load a saved model from disk."""
    model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    model_path = model_dir / f"{name}.json"
    meta_path = model_dir / f"{name}_meta.json"

    if not model_path.exists():
        raise FileNotFoundError(f"No model found at {model_path}")

    model = XGBClassifier()
    model.load_model(str(model_path))

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        model._feature_names = np.array(meta["feature_names"])

    return model


def predict_matchup(
    model: XGBClassifier,
    matchup_features: dict[str, float],
) -> dict:
    """Predict the outcome of a single matchup.

    Args:
        model: Trained XGBClassifier.
        matchup_features: Feature dict from build_matchup_features.

    Returns:
        Dict with prediction, home_win_prob, away_win_prob.
    """
    feature_names = list(model._feature_names)

    # Build feature vector in correct order, filling missing with 0
    x = np.array([matchup_features.get(f, 0.0) for f in feature_names]).reshape(1, -1)

    prob = model.predict_proba(x)[0]
    pred = model.predict(x)[0]

    return {
        "home_win_prediction": bool(pred),
        "home_win_probability": float(prob[1]),
        "away_win_probability": float(prob[0]),
    }


def get_feature_importance(model: XGBClassifier, top_n: int = 20) -> pd.DataFrame:
    """Get top feature importances from the model."""
    importance = model.feature_importances_
    feature_names = model._feature_names

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    }).sort_values("importance", ascending=False)

    return df.head(top_n).reset_index(drop=True)
