"""Variables temporelles et choix des colonnes d'entrée."""
from pathlib import Path

from src.preprocessing import preprocess, SENSORS, TARGET

# Autorisées : capteurs + météo + temps
# Interdites (fuite de données) : C6H6(GT), NOx(GT), NO2(GT), NMHC(GT)
# Pas de "month" : janv.-avril 2005 n'existent que dans le test
FEATURES = SENSORS + ["T", "RH", "AH", "hour", "dayofweek"]


def add_time_features(df):
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.day_of_week  # 0 = lundi
    return df


def get_X_y(df):
    return df[FEATURES], df[TARGET]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    df = preprocess(root / "data" / "raw" / "AirQualityUCI.csv")
    df = add_time_features(df)

    # On garde datetime + cible + entrées (utile pour le split chronologique)
    out = df[["datetime", TARGET] + FEATURES]
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    out.to_csv(root / "data" / "processed" / "airquality_clean.csv", index=False)

    print("Fichier sauvegardé : data/processed/airquality_clean.csv")
    print("Forme :", out.shape)
    print("Période :", out["datetime"].min(), "->", out["datetime"].max())
    print("\nManquants restants par colonne :")
    print(out.isna().sum()[lambda s: s > 0])