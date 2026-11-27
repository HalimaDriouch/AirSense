"""Entraîne les modèles, choisit le meilleur et sauvegarde tout.

Lancer depuis AirSense/ :  python -m src.train
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.evaluate import compute_importance, evaluate_models, metrics
from src.feature_extraction import FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FRAC = 0.80
BASELINE = "Baseline (moyenne)"


def make_pipe(model):
    """Imputation (médiane) puis normalisation, ajustées sur le train seulement."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def get_models():
    return {
        BASELINE: make_pipe(DummyRegressor(strategy="mean")),
        "Linear Regression": make_pipe(LinearRegression()),
        "Random Forest": make_pipe(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        "Gradient Boosting": make_pipe(GradientBoostingRegressor(random_state=42)),
        "SVR": make_pipe(SVR(kernel="rbf", C=10, epsilon=0.1)),
    }


def chronological_split(df, train_frac=TRAIN_FRAC):
    """Les premières lignes (dans le temps) pour le train, les dernières pour le test."""
    df = df.sort_values("datetime").reset_index(drop=True)
    cut = int(len(df) * train_frac)
    return df.iloc[:cut], df.iloc[cut:]


def main():
    df = pd.read_csv(ROOT / "data" / "processed" / "airquality_clean.csv",
                     parse_dates=["datetime"])
    train, test = chronological_split(df)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    print(f"Train : {len(train)} lignes | Test : {len(test)} lignes "
          f"(coupure {test['datetime'].min()})")

    fitted = {}
    for name, pipe in get_models().items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        print("Entraîné :", name)

    results = evaluate_models(fitted, X_train, y_train, X_test, y_test)
    print("\n", results.sort_values("RMSE_test"))

    candidates = results.drop(index=BASELINE)
    best_name = candidates["RMSE_test"].idxmin()
    best_pipe = fitted[best_name]
    print("\nMeilleur modèle :", best_name)

    imp = compute_importance(best_pipe, X_test, y_test, FEATURES)

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ROOT / "models" / "best_model.pkl")
    meta = {
        "best_model": best_name,
        "features": FEATURES,
        "target": TARGET,
        "train_frac": TRAIN_FRAC,
        "cut_datetime": str(test["datetime"].min()),
        "test_metrics": metrics(y_test, best_pipe.predict(X_test)),
    }
    with open(ROOT / "models" / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    results.to_csv(ROOT / "data" / "processed" / "model_results.csv")
    imp.to_csv(ROOT / "data" / "processed" / "feature_importance.csv", index=False)
    print("Sauvegardé : models/best_model.pkl, model_meta.json, model_results.csv, feature_importance.csv")


if __name__ == "__main__":
    main()