"""Charge le modèle sauvegardé et prédit le CO calibré."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.feature_extraction import FEATURES

ROOT = Path(__file__).resolve().parents[1]


def load_model():
    """Retourne (pipeline, meta) depuis models/."""
    model = joblib.load(ROOT / "models" / "best_model.pkl")
    with open(ROOT / "models" / "model_meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def prepare_input(df):
    """Met un tableau utilisateur au format attendu par le modèle.

    Accepte :
      - un CSV au format UCI brut (colonnes Date, Time ; -200 = manquant) ;
      - un tableau avec une colonne 'datetime' ;
      - un tableau avec déjà 'hour' et 'dayofweek'.
    Lève une ValueError claire s'il manque des colonnes.
    """
    df = df.copy()

    # Format UCI brut : Date (jj/mm/aaaa) + Time (hh.mm.ss)
    if "Date" in df.columns and "Time" in df.columns and "datetime" not in df.columns:
        df["datetime"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            format="%d/%m/%Y %H.%M.%S", errors="coerce")

    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df["hour"] = df["datetime"].dt.hour
        df["dayofweek"] = df["datetime"].dt.day_of_week

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    return X.replace(-200, np.nan)   # -200 = code « manquant » du dataset


def predict(df):
    """Retourne un DataFrame avec le CO calibré et un intervalle indicatif (± RMSE du test)."""
    model, meta = load_model()
    X = prepare_input(df)
    rmse = meta["test_metrics"]["RMSE"]
    pred = np.clip(model.predict(X), 0, None)    # le CO ne peut pas être négatif
    return pd.DataFrame({
        "CO_calibre": pred,
        "CO_bas": np.clip(pred - rmse, 0, None),
        "CO_haut": pred + rmse,
    }, index=X.index)


if __name__ == "__main__":
    # Test rapide : prédire 5 lignes du fichier propre
    data = pd.read_csv(ROOT / "data" / "processed" / "airquality_clean.csv")
    sample = data.tail(5)
    out = predict(sample)
    out["CO_reel"] = sample["CO(GT)"].values
    print(out.round(2))