"""Métriques et importance des variables."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance


def metrics(y_true, y_pred):
    """MAE, RMSE et R² pour un jeu de prédictions."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def evaluate_models(fitted, X_train, y_train, X_test, y_test):
    """Tableau des métriques train et test pour chaque modèle ajusté."""
    rows = []
    for name, pipe in fitted.items():
        tr = metrics(y_train, pipe.predict(X_train))
        te = metrics(y_test, pipe.predict(X_test))
        rows.append({
            "Modele": name,
            "MAE_train": tr["MAE"], "RMSE_train": tr["RMSE"], "R2_train": tr["R2"],
            "MAE_test": te["MAE"], "RMSE_test": te["RMSE"], "R2_test": te["R2"],
        })
    return pd.DataFrame(rows).set_index("Modele").round(3)


def compute_importance(pipe, X_test, y_test, features):
    """Importance par permutation, calculée sur le test (hausse de la MAE)."""
    perm = permutation_importance(
        pipe, X_test, y_test, scoring="neg_mean_absolute_error",
        n_repeats=10, random_state=42, n_jobs=-1,
    )
    imp = pd.DataFrame({
        "variable": features,
        "hausse_MAE": perm.importances_mean,
        "ecart_type": perm.importances_std,
    })
    return imp.sort_values("hausse_MAE", ascending=False).reset_index(drop=True)