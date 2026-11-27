"""Lecture et nettoyage du dataset UCI Air Quality."""
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_CODE = -200
SENSORS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)",
           "PT08.S4(NO2)", "PT08.S5(O3)"]
TARGET = "CO(GT)"


def load_raw(path):
    """Lit le CSV brut (séparateur ';', décimale ',')."""
    df = pd.read_csv(path, sep=";", decimal=",")
    # Colonnes et lignes totalement vides en fin de fichier
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    return df


def add_datetime(df):
    """Crée la colonne datetime à partir de Date (jj/mm/aaaa) et Time (hh.mm.ss)."""
    df = df.copy()
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S"
    )
    df = df.drop(columns=["Date", "Time"])
    return df.sort_values("datetime").reset_index(drop=True)


def replace_missing(df):
    """Remplace -200 par NaN dans les colonnes numériques."""
    df = df.copy()
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].replace(MISSING_CODE, np.nan)
    return df


def clean(df):
    """Applique les décisions de l'EDA."""
    df = df.copy()
    # 1. NMHC(GT) : 90 % de manquants -> exclue
    df = df.drop(columns=["NMHC(GT)"])
    # 2. Pannes du boîtier : aucun capteur n'a répondu
    df = df.dropna(subset=SENSORS, how="all")
    # 3. Pas de cible = pas d'exemple (on n'invente pas la cible)
    df = df.dropna(subset=[TARGET])
    return df.reset_index(drop=True)


def preprocess(raw_path):
    df = load_raw(raw_path)
    df = add_datetime(df)
    df = replace_missing(df)
    n0 = len(df)
    df = clean(df)
    print(f"Lignes : {n0} -> {len(df)} ({n0 - len(df)} supprimées)")
    return df