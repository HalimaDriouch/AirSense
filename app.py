"""AirSense - Intelligent Air Quality Monitoring & Prediction System (Streamlit, 5 pages)."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

from src.evaluate import metrics
from src.feature_extraction import FEATURES, TARGET
from src.predict import load_model, predict, prepare_input
from src.train import chronological_split, get_models

ROOT = Path(__file__).resolve().parent
DAYS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
SENSORS = [f for f in FEATURES if f.startswith("PT08")]
METEO = ["T", "RH", "AH"]
S1 = "PT08.S1(CO)"
UNIT = "mg/m³"

st.set_page_config(page_title="AirSense", page_icon="🌫️", layout="wide")


# ---------- utilitaires d'affichage (compatibles avec plusieurs versions de Streamlit) ----------
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_df(df):
    try:
        st.dataframe(df, width="stretch")
    except TypeError:
        st.dataframe(df, use_container_width=True)


# ---------- chargement (mis en cache) ----------
@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_data():
    df = pd.read_csv(ROOT / "data" / "processed" / "airquality_clean.csv",
                     parse_dates=["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


@st.cache_data
def get_tables():
    res = pd.read_csv(ROOT / "data" / "processed" / "model_results.csv", index_col=0)
    imp = pd.read_csv(ROOT / "data" / "processed" / "feature_importance.csv")
    return res, imp


@st.cache_resource
def get_raw_model():
    """Estimation « brute » : conversion linéaire du seul capteur PT08.S1, ajustée sur le train."""
    train, _ = chronological_split(get_data())
    return LinearRegression().fit(train[[S1]], train[TARGET])


@st.cache_data
def get_test_predictions():
    model, _ = get_model()
    _, test = chronological_split(get_data())
    test = test.copy()
    test["calibre"] = np.clip(model.predict(test[FEATURES]), 0, None)
    test["brut"] = np.clip(get_raw_model().predict(test[[S1]]), 0, None)
    return test


try:
    model, meta = get_model()
    data = get_data()
    results, importance = get_tables()
except FileNotFoundError as e:
    st.error(f"Fichier introuvable : {e}. Lance d'abord : python -m src.feature_extraction "
             "puis python -m src.train")
    st.stop()

RMSE = meta["test_metrics"]["RMSE"]
CUT = pd.Timestamp(meta["cut_datetime"])


# ---------- lecture d'un CSV utilisateur ----------
def read_user_csv(uploaded):
    text = uploaded.getvalue().decode("utf-8-sig", errors="replace")
    first = text.splitlines()[0] if text else ""
    if ";" in first:                                   # format UCI brut
        df = pd.read_csv(io.StringIO(text), sep=";", decimal=",")
    else:
        df = pd.read_csv(io.StringIO(text))
    return df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)


def run_predictions(df):
    """Tableau : temps, estimation brute (S1 seul), CO calibré, intervalle, et CO réel s'il existe."""
    out = predict(df)
    X = prepare_input(df)
    raw = pd.Series(np.nan, index=X.index)
    ok = X[S1].notna()
    if ok.any():
        raw[ok] = np.clip(get_raw_model().predict(X.loc[ok, [S1]]), 0, None)
    out.insert(0, "CO_brut_S1", raw)

    if "datetime" in df.columns:
        t = pd.to_datetime(df["datetime"], errors="coerce")
    elif {"Date", "Time"} <= set(df.columns):
        t = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str),
                           format="%d/%m/%Y %H.%M.%S", errors="coerce")
    else:
        t = pd.Series(range(len(df)), index=df.index)
    out.insert(0, "temps", t)

    if TARGET in df.columns:
        out["CO_reel"] = pd.to_numeric(df[TARGET], errors="coerce").replace(-200, np.nan)
    out["alerte"] = alert_column(X)
    return out


def plot_prediction_table(out, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=out["temps"], y=out["CO_haut"], line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=out["temps"], y=out["CO_bas"], fill="tonexty",
                             line=dict(width=0), name="Intervalle (± RMSE test)",
                             fillcolor="rgba(100,100,255,0.2)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=out["temps"], y=out["CO_brut_S1"], name="Brut (S1 seul)",
                             line=dict(width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=out["temps"], y=out["CO_calibre"], name="Calibré (modèle)",
                             line=dict(width=2)))
    if "CO_reel" in out:
        fig.add_trace(go.Scatter(x=out["temps"], y=out["CO_reel"], name="Réel (analyseur)",
                                 line=dict(width=2, color="black")))
    fig.update_layout(title=title, yaxis_title=f"CO ({UNIT})", height=420,
                      legend=dict(orientation="h", y=-0.2))
    show(fig)


def metric_comparison(out, label="Métriques"):
    """MAE/RMSE/R² du brut et du calibré face au CO réel."""
    d = out.dropna(subset=["CO_reel", "CO_brut_S1"])
    if len(d) < 3:
        st.info(f"{label} : pas assez de lignes avec un CO réel pour calculer les métriques.")
        return
    m_raw, m_cal = metrics(d["CO_reel"], d["CO_brut_S1"]), metrics(d["CO_reel"], d["CO_calibre"])
    comp = pd.DataFrame({"Brut (S1 seul)": m_raw, "Calibré (modèle)": m_cal}).T.round(3)
    st.caption(f"{label} : {len(d)} lignes ayant un CO réel")
    show_df(comp)


# ---------- contrôle de la qualité des entrées ----------
@st.cache_data
def get_ranges():
    """Min et max de chaque entrée sur la période d'entraînement."""
    train, _ = chronological_split(get_data())
    return train[FEATURES].agg(["min", "max"])


def quality_flags(X):
    """Trois masques : valeur absente, valeur hors plage d'entraînement, ligne sans aucun capteur."""
    rng = get_ranges()
    missing = X.isna()
    out_of_range = (X < rng.loc["min"]) | (X > rng.loc["max"])   # NaN -> False
    no_sensor = X[SENSORS].isna().all(axis=1)
    return missing, out_of_range, no_sensor


def alert_column(X):
    """Un court texte par ligne : ce qui cloche dans ses entrées (vide si tout va bien)."""
    missing, oor, no_sensor = quality_flags(X)
    texts = []
    for i in X.index:
        parts = []
        if no_sensor[i]:
            parts.append("aucun capteur : estimation peu fiable")
        elif missing.loc[i].any():
            parts.append("valeur absente remplacée par la médiane")
        if oor.loc[i].any():
            parts.append("hors plage d'entraînement")
        texts.append(", ".join(parts))
    return pd.Series(texts, index=X.index)


def show_quality_warnings(df):
    """Affiche des avertissements clairs si les entrées sont douteuses."""
    X = prepare_input(df)
    missing, oor, no_sensor = quality_flags(X)
    n = len(X)
    if no_sensor.any():
        st.warning(f"**{int(no_sensor.sum())} ligne(s) sans aucun capteur** (sur {n}) : "
                   "le modèle ne voit que des valeurs de remplacement, son estimation n'a "
                   "aucune valeur. Ces lignes sont exclues des métriques.")
    partial = missing.any(axis=1) & ~no_sensor
    if partial.any():
        cols = ", ".join(missing.columns[missing[partial].any()])
        st.warning(f"**{int(missing.sum().sum())} valeur(s) absente(s) ou illisible(s)** "
                   f"remplacée(s) par la médiane de l'entraînement, sur {int(partial.sum())} ligne(s) "
                   f"(colonnes : {cols}). L'estimation de ces lignes est moins fiable.")
    if oor.any().any():
        cols = ", ".join(oor.columns[oor.any()])
        st.warning(f"**{int(oor.sum().sum())} valeur(s) hors de la plage vue à l'entraînement** "
                   f"sur {int(oor.any(axis=1).sum())} ligne(s) (colonnes : {cols}). "
                   "Le modèle n'a jamais vu de telles valeurs : extrapolation peu fiable. "
                   "Vérifie les unités, une panne de capteur, ou une météo exceptionnelle.")


def show_upload_metrics(out):
    """Métriques d'un fichier uploadé, en séparant la période d'entraînement du reste."""
    t = out["temps"]
    if not pd.api.types.is_datetime64_any_dtype(t):
        metric_comparison(out, "Métriques (fichier sans date : impossible de savoir si certaines "
                               "lignes datent de l'entraînement)")
        return
    n_old = int((t < CUT).sum())
    if n_old == 0:
        metric_comparison(out, "Métriques")
        return
    st.warning(f"**{n_old} ligne(s) datent de la période d'entraînement** (avant le {CUT:%d/%m/%Y}). "
               "Le modèle les a déjà vues : les métriques calculées dessus sont **trop optimistes**. "
               "Cite plutôt celles de la période de test seule.")
    metric_comparison(out[t >= CUT], "Période de test seule (à citer)")
    metric_comparison(out, "Toutes les lignes (optimiste, entraînement inclus)")


# ---------- quelles entrées comptent ? ----------
@st.cache_data
def get_ablation(model_name):
    """Réentraîne le meilleur modèle avec moins d'entrées et mesure le RMSE sur le test."""
    train, test = chronological_split(get_data())
    sensors_only = [f for f in FEATURES if f.startswith("PT08")]
    sets = {
        "Les 10 entrées (modèle livré)": FEATURES,
        "Capteurs seuls (sans météo ni temps)": sensors_only,
        "Sans l'heure ni le jour": [f for f in FEATURES if f not in ("hour", "dayofweek")],
        "S2 seul": ["PT08.S2(NMHC)"],
        "S1 seul": [S1],
    }
    rows = []
    for name, feats in sets.items():
        pipe = get_models()[model_name].fit(train[feats], train[TARGET])
        m = metrics(test[TARGET], pipe.predict(test[feats]))
        rows.append({"Entrées utilisées": name, "RMSE test": round(m["RMSE"], 3),
                     "R² test": round(m["R2"], 3)})
    return pd.DataFrame(rows).set_index("Entrées utilisées")


# ---------- navigation ----------
PAGES = ["1. Dashboard", "2. Air Quality Analysis", "3. ML Prediction",
         "4. Model Comparison", "5. Explainability"]
st.sidebar.title("🌫️ AirSense")
page = st.sidebar.radio("Navigation", PAGES)
st.sidebar.caption(f"Modèle : **{meta['best_model']}**")
st.sidebar.caption("Prototype de recherche, pas un appareil réglementaire.")


# =====================================================================
# 1. DASHBOARD
# =====================================================================
if page == PAGES[0]:
    st.title("Dashboard")
    st.write("Des capteurs bon marché mesurent mal le CO. AirSense apprend à les corriger "
             "en s'appuyant sur un analyseur de référence certifié.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mesures utilisées", f"{len(data):,}".replace(",", " "))
    c2.caption("Période")
    c2.markdown(f"**{data['datetime'].min():%d/%m/%Y}** → **{data['datetime'].max():%d/%m/%Y}**")
    c3.metric(f"CO moyen ({UNIT})", f"{data[TARGET].mean():.2f}")
    c4.metric("R² du meilleur modèle (test)", f"{meta['test_metrics']['R2']:.3f}")

    daily = data.set_index("datetime")[TARGET].resample("D").mean().reset_index()
    fig = px.line(daily, x="datetime", y=TARGET, title="CO moyen par jour (analyseur de référence)")
    fig.add_shape(type="line", x0=CUT, x1=CUT, y0=0, y1=1, yref="paper", line=dict(dash="dash"))
    fig.add_annotation(x=CUT, y=1, yref="paper", text="Début du test", showarrow=False,
                       yanchor="bottom")
    fig.update_layout(yaxis_title=f"CO ({UNIT})", height=380)
    show(fig)

    a, b = st.columns(2)
    hourly = data.groupby("hour")[TARGET].mean().reset_index()
    fig = px.bar(hourly, x="hour", y=TARGET, title="CO moyen selon l'heure")
    fig.update_layout(xaxis_title="Heure", yaxis_title=f"CO ({UNIT})")
    with a:
        show(fig)
    dow = data.groupby("dayofweek")[TARGET].mean()
    dow.index = [DAYS[i] for i in dow.index]
    fig = px.bar(dow.reset_index(), x="index", y=TARGET, title="CO moyen selon le jour")
    fig.update_layout(xaxis_title="", yaxis_title=f"CO ({UNIT})")
    with b:
        show(fig)


# =====================================================================
# 2. AIR QUALITY ANALYSIS
# =====================================================================
elif page == PAGES[1]:
    st.title("Air Quality Analysis")

    st.subheader("Corrélations")
    cols = [TARGET] + SENSORS + METEO
    fig = px.imshow(data[cols].corr(), text_auto=".2f", zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r", aspect="auto")
    fig.update_layout(height=480)
    show(fig)
    st.caption("Plus la valeur est proche de 1 (ou -1), plus deux colonnes évoluent ensemble.")

    st.subheader("Un capteur face au CO réel")
    c1, c2 = st.columns(2)
    sensor = c1.selectbox("Capteur", SENSORS, index=SENSORS.index(S1))
    color = c2.selectbox("Colorer par", METEO + ["hour"])
    fig = px.scatter(data, x=sensor, y=TARGET, color=color, opacity=0.5,
                     color_continuous_scale="Viridis")
    fig.update_layout(yaxis_title=f"CO réel ({UNIT})", height=420)
    show(fig)

    st.subheader("La météo change-t-elle la fiabilité du capteur ?")
    st.write(f"Corrélation entre **{sensor}** et le CO, selon la température et l'humidité "
             "(données coupées en 3 groupes de même taille).")
    rows = []
    for var in ["T", "RH"]:
        groups = pd.qcut(data[var], 3, labels=["bas", "moyen", "haut"])
        row = {"Variable": var}
        for g in ["bas", "moyen", "haut"]:
            sub = data[groups == g]
            row[g] = round(sub[sensor].corr(sub[TARGET]), 3)
        rows.append(row)
    show_df(pd.DataFrame(rows).set_index("Variable"))
    st.caption("Si les trois valeurs restent proches, la météo dégrade peu le capteur. "
               "Un effet modéré ne doit pas être surévalué.")


# =====================================================================
# 3. ML PREDICTION
# =====================================================================
elif page == PAGES[2]:
    st.title("ML Prediction : mesure brute vs calibrée")
    st.info("Le capteur bon marché ne donne pas des mg/m³. L'estimation **brute** est une simple "
            "conversion linéaire du seul capteur PT08.S1 (ajustée sur la période d'entraînement). "
            "L'estimation **calibrée** utilise le modèle complet.")

    tab1, tab2, tab3 = st.tabs(["Saisie manuelle", "Upload CSV", "Exemple de démo"])

    # ---- saisie manuelle
    with tab1:
        values = {}
        cols = st.columns(2)
        for i, f in enumerate(SENSORS + METEO):
            lo, hi, med = float(data[f].min()), float(data[f].max()), float(data[f].median())
            values[f] = cols[i % 2].number_input(f, min_value=lo, max_value=hi, value=med,
                                                 key=f"in_{f}")
        values["hour"] = st.slider("Heure", 0, 23, 8)
        values["dayofweek"] = DAYS.index(st.selectbox("Jour", DAYS, index=1))

        if st.button("Estimer le CO"):
            row = pd.DataFrame([values])
            res = run_predictions(row).iloc[0]
            if res["alerte"]:
                st.warning(f"Attention : {res['alerte']}.")
            c1, c2 = st.columns(2)
            c1.metric(f"Brut (S1 seul), {UNIT}", f"{res['CO_brut_S1']:.2f}")
            c2.metric(f"Calibré (modèle), {UNIT}", f"{res['CO_calibre']:.2f}")
            st.write(f"Intervalle indicatif : **{res['CO_bas']:.2f} à {res['CO_haut']:.2f} {UNIT}** "
                     f"(± RMSE du test = {RMSE:.2f})")
            fig = go.Figure(go.Bar(
                x=["Brut (S1 seul)", "Calibré (modèle)"],
                y=[res["CO_brut_S1"], res["CO_calibre"]],
                error_y=dict(type="data", symmetric=False, array=[0, RMSE],
                             arrayminus=[0, min(RMSE, float(res["CO_calibre"]))],
                             visible=True)))
            fig.update_layout(yaxis_title=f"CO ({UNIT})", height=320)
            show(fig)

    # ---- upload
    with tab2:
        st.write("Colonnes attendues : " + ", ".join(SENSORS + METEO) +
                 ", plus `datetime` (ou `Date` et `Time` au format UCI), ou directement "
                 "`hour` et `dayofweek`. Si `CO(GT)` est présent, il sert de vérité terrain.")
        up = st.file_uploader("Fichier CSV", type=["csv"])
        if up is not None:
            try:
                df_up = read_user_csv(up)
                out = run_predictions(df_up)
            except Exception as e:
                st.error(f"Impossible de traiter ce fichier : {e}")
            else:
                st.success(f"{len(out)} lignes traitées.")
                show_quality_warnings(df_up)
                plot_prediction_table(out, "Brut vs calibré")
                if "CO_reel" in out:
                    show_upload_metrics(out)
                shown = out.head(200).copy()
                num = shown.select_dtypes("number").columns
                shown[num] = shown[num].round(3)
                show_df(shown)
                st.download_button("Télécharger les résultats (CSV)",
                                   out.to_csv(index=False).encode("utf-8"),
                                   "airsense_predictions.csv", "text/csv")

    # ---- démo
    with tab3:
        st.write("Une fenêtre de la période de **test** (données jamais vues par le modèle).")
        test = get_test_predictions()
        dmin, dmax = test["datetime"].min().date(), test["datetime"].max().date()
        c1, c2 = st.columns(2)
        start = c1.date_input("Début", value=dmin, min_value=dmin, max_value=dmax)
        n_days = c2.slider("Durée (jours)", 1, 14, 3)
        win = test[(test["datetime"] >= pd.Timestamp(start)) &
                   (test["datetime"] < pd.Timestamp(start) + pd.Timedelta(days=n_days))]
        if len(win) < 3:
            st.warning("Pas assez de données dans cette fenêtre, choisis une autre date.")
        else:
            out = pd.DataFrame({
                "temps": win["datetime"], "CO_brut_S1": win["brut"],
                "CO_calibre": win["calibre"],
                "CO_bas": np.clip(win["calibre"] - RMSE, 0, None),
                "CO_haut": win["calibre"] + RMSE, "CO_reel": win[TARGET]})
            plot_prediction_table(out, "Démo : réel, brut et calibré")
            metric_comparison(out)

        sample = test[["datetime"] + SENSORS + METEO + [TARGET]].head(300)
        st.download_button("Télécharger un CSV d'exemple (300 lignes) pour tester l'upload",
                           sample.to_csv(index=False).encode("utf-8"),
                           "airsense_exemple.csv", "text/csv")


# =====================================================================
# 4. MODEL COMPARISON
# =====================================================================
elif page == PAGES[3]:
    st.title("Model Comparison")
    test = get_test_predictions()
    m_raw = metrics(test[TARGET], test["brut"])

    table = results[["MAE_test", "RMSE_test", "R2_test"]].copy()
    table.loc["Brut (S1 seul, linéaire)"] = [round(m_raw["MAE"], 3), round(m_raw["RMSE"], 3),
                                             round(m_raw["R2"], 3)]
    st.subheader("Résultats sur la période de test")
    show_df(table.sort_values("RMSE_test"))
    st.caption("Plus MAE et RMSE sont bas, mieux c'est. Plus R² est proche de 1, mieux c'est. "
               "La baseline prédit toujours la moyenne : un modèle doit la battre.")

    models_only = results.drop(index="Baseline (moyenne)", errors="ignore").sort_values("RMSE_test")
    best, second = models_only.index[0], models_only.index[1]
    gap = models_only["RMSE_test"].iloc[1] - models_only["RMSE_test"].iloc[0]
    st.write(f"Meilleur RMSE : **{best}**. Écart avec le suivant ({second}) : **{gap:.3f} {UNIT}**. "
             "Un écart aussi petit ne permet pas de conclure à une vraie supériorité.")

    a, b = st.columns(2)
    long = models_only.reset_index().melt(id_vars="Modele", value_vars=["RMSE_train", "RMSE_test"],
                                          var_name="Jeu", value_name="RMSE")
    fig = px.bar(long, x="Modele", y="RMSE", color="Jeu", barmode="group",
                 title="RMSE : train vs test")
    with a:
        show(fig)
    fig = px.bar(models_only.reset_index(), x="Modele", y="R2_test", title="R² sur le test")
    fig.update_yaxes(range=[0, 1])
    with b:
        show(fig)

    st.subheader("Sur-apprentissage")
    gap_df = (models_only["R2_train"] - models_only["R2_test"]).rename("R² train − R² test").round(3)
    show_df(gap_df.to_frame())
    st.caption("Un grand écart signifie que le modèle a appris les exemples par cœur "
               "au lieu de comprendre la règle.")


# =====================================================================
# 5. EXPLAINABILITY
# =====================================================================
else:
    st.title("Explainability")
    st.subheader(f"Importance des variables ({meta['best_model']})")
    st.write("On brouille une colonne à la fois et on regarde de combien l'erreur augmente. "
             "Plus elle augmente, plus la variable compte.")
    imp = importance.sort_values("hausse_MAE")
    fig = px.bar(imp, x="hausse_MAE", y="variable", orientation="h", error_x="ecart_type")
    fig.update_layout(xaxis_title=f"Hausse de la MAE ({UNIT})", yaxis_title="", height=420)
    show(fig)
    st.caption("Attention : des variables très corrélées entre elles (les capteurs PT08) "
               "se partagent le crédit. Une valeur proche de 0 ou négative signifie "
               "« pas d'effet détectable ».")

    st.subheader("Quelles entrées comptent vraiment ?")
    st.write("On réentraîne le même modèle avec moins d'entrées. Plus le RMSE monte, "
             "plus ce qu'on a retiré servait.")
    with st.spinner("Réentraînement du modèle avec moins d'entrées (quelques secondes)…"):
        abl = get_ablation(meta["best_model"])
    show_df(abl)
    st.info("**L'heure aide un peu le modèle, mais ce n'est pas une mesure de pollution.** "
            "Elle décrit le rythme du trafic (pointes du matin et du soir). Une partie du gain "
            "vient donc de ce motif quotidien, et pas seulement de la correction des capteurs. "
            "Ces écarts viennent d'un seul découpage train/test : ils donnent un ordre de "
            "grandeur, pas une preuve.")

    test = get_test_predictions()
    test = test.assign(erreur=test["calibre"] - test[TARGET])

    st.subheader("Où le modèle se trompe-t-il ?")
    bins = pd.cut(test[TARGET], [0, 1, 2, 4, np.inf], labels=["0-1", "1-2", "2-4", "> 4"],
                  include_lowest=True)
    by_level = test.groupby(bins, observed=True)["erreur"].agg(["mean", "count"]).reset_index()
    by_level.columns = ["Niveau de CO réel", "Biais moyen", "Nb mesures"]
    fig = px.bar(by_level, x="Niveau de CO réel", y="Biais moyen",
                 title=f"Biais moyen (prédit − réel) selon le niveau de CO, en {UNIT}")
    show(fig)
    st.caption("Biais positif : le modèle surestime. Biais négatif : il sous-estime.")
    show_df(by_level.round(3))

    st.subheader("L'erreur grandit-elle avec le temps ?")
    monthly = (test.assign(abs_err=test["erreur"].abs())
               .groupby(test["datetime"].dt.to_period("M").astype(str))["abs_err"]
               .agg(["mean", "count"]).reset_index())
    monthly.columns = ["Mois", "MAE", "Nb mesures"]
    show_df(monthly.round(3))
    st.caption("Un mois avec très peu de mesures n'est pas comparable aux autres.")

    st.subheader("Limites")
    st.markdown(
        "- **Prototype de recherche**, pas un appareil réglementaire.\n"
        "- Données d'**une seule ville italienne**, 2004-2005 : rien ne garantit la même "
        "précision ailleurs ou aujourd'hui.\n"
        "- Les capteurs bon marché **vieillissent** : un modèle figé peut perdre en précision.\n"
        "- L'intervalle affiché (± RMSE du test) est **indicatif**, pas une garantie statistique.\n"
        "- Le modèle est moins fiable sur les **valeurs extrêmes** (voir le biais par niveau).\n"
        "- Le modèle n'a pas de variable de saison : les mois non vus à l'entraînement "
        "restent une inconnue."
    )