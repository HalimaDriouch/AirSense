# AirSense — Intelligent Air Quality Monitoring & Prediction System

Mini-projet du module « Programmation avancée d'IA » (Master 1 IA, Faculté des Sciences Semlalia, Université Cadi Ayyad).

**Idée.** Les capteurs de pollution bon marché mesurent mal. AirSense apprend, par machine learning, à **calibrer** leurs mesures pour estimer la vraie concentration de CO, mesurée par un analyseur de référence certifié.

> Prototype de recherche. Ce n'est pas un appareil réglementaire.

## Données

- **UCI Air Quality** (id UCI : 360) : mesures horaires d'une ville italienne, du 10/03/2004 au 04/04/2005 (9 357 lignes, 15 colonnes). Valeurs manquantes codées `-200`.
- **Cible** : `CO(GT)` (CO de l'analyseur de référence, en mg/m³).
- **Entrées** : 5 capteurs (`PT08.S1` à `PT08.S5`), température `T`, humidité relative `RH`, humidité absolue `AH`, heure et jour de la semaine.
- **Exclues (fuite de données)** : `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`, `NMHC(GT)` sont des mesures de référence, pas des capteurs. `NMHC(GT)` est aussi manquante à 90 %.
- **Nettoyage** : les 366 lignes de panne du boîtier (aucun capteur) et les lignes sans `CO(GT)` sont supprimées. Il reste **7 344 lignes**.

## Méthode

- Split **chronologique** : 80 % des lignes pour l'entraînement (jusqu'au 28/01/2005), 20 % pour le test (28/01/2005 → 04/04/2005).
- Pipeline scikit-learn : imputation par la médiane puis normalisation, ajustées **uniquement sur le train**.
- Modèles : Linear Regression, Random Forest, Gradient Boosting, SVR, plus une baseline (prédire toujours la moyenne).
- Métriques : MAE, RMSE, R². Importance des variables par permutation.

## Résultats (période de test)

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Gradient Boosting | 0,317 | 0,469 | 0,870 |
| Linear Regression | 0,349 | 0,486 | 0,860 |
| Random Forest | 0,334 | 0,495 | 0,855 |
| SVR | 0,387 | 0,543 | 0,826 |
| Baseline (moyenne) | 1,068 | 1,320 | -0,030 |

Les trois premiers modèles sont très proches : l'écart n'est pas décisif. Une validation croisée temporelle sur l'entraînement seul donne le même classement. La variable la plus importante est `PT08.S2(NMHC)`.

Par rapport au capteur `PT08.S1` seul (conversion linéaire, RMSE 0,720), le modèle calibré réduit l'erreur de 35 %. Sans l'heure ni le jour, le RMSE monte de 0,469 à 0,516 : l'heure apporte un petit gain, car elle décrit le rythme du trafic.

## Structure du projet

```
AirSense/
├── data/
│   ├── raw/AirQualityUCI.csv        données originales, jamais modifiées
│   └── processed/                   données nettoyées, résultats des modèles
├── notebooks/
│   ├── 01_EDA.ipynb                 exploration et analyse
│   └── 02_Machine_Learning.ipynb    entraînement, comparaison, explicabilité
├── src/
│   ├── download_data.py             télécharge le jeu UCI dans data/raw/
│   ├── preprocessing.py             lecture, -200 → NaN, nettoyage
│   ├── feature_extraction.py        variables de temps, choix des entrées
│   ├── train.py                     split, entraînement, sauvegarde du meilleur modèle
│   ├── evaluate.py                  MAE, RMSE, R², importance des variables
│   └── predict.py                   charge le modèle et prédit
├── models/                          best_model.pkl, model_meta.json
├── app.py                           application Streamlit (5 pages)
├── requirements.txt
└── README.md
```

## Installation (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Le projet a été développé avec Python 3.14 et scikit-learn 1.9.1. Le modèle `best_model.pkl` a été sauvegardé avec cette version : avec une autre version, relancer `python -m src.train` pour le régénérer.

Données : placer `AirQualityUCI.csv` dans `data/raw/` (séparateur `;`, décimale `,`), ou les télécharger avec :

```
python -m src.download_data
```

## Exécution

Depuis le dossier `AirSense/` :

```
python -m src.feature_extraction     # nettoie les données → data/processed/
python -m src.train                  # entraîne, compare, sauvegarde le meilleur modèle
python -m src.predict                # test rapide de prédiction
streamlit run app.py                 # lance l'application
```

L'application s'ouvre sur `http://localhost:8501`.

## Application (5 pages)

1. **Dashboard** : chiffres clés et graphiques temporels.
2. **Air Quality Analysis** : corrélations, influence de la météo.
3. **ML Prediction** : saisie manuelle, upload d'un CSV, exemple de démo. Compare une estimation « brute » (conversion linéaire du seul capteur `PT08.S1`) à l'estimation « calibrée » (modèle complet), avec un intervalle indicatif (± RMSE du test). L'app avertit si des valeurs sont absentes (remplacées par la médiane), hors de la plage d'entraînement, ou si une ligne n'a aucun capteur. Pour un fichier uploadé, les métriques de la période de test sont séparées de celles de la période d'entraînement (trop optimistes).
4. **Model Comparison** : tableau et graphiques des métriques, sur-apprentissage.
5. **Explainability** : importance des variables, effet du retrait de certaines entrées (heure, météo), biais par niveau de CO, erreur par mois, limites.

## Limites

- Données d'une seule ville, sur une seule année : aucune garantie ailleurs.
- Les capteurs bon marché vieillissent, un modèle figé peut perdre en précision.
- Le modèle sous-estime les fortes pointes (biais de -0,39 mg/m³ au-dessus de 4 mg/m³) et surestime les très faibles valeurs.
- L'intervalle d'erreur affiché est indicatif, pas une garantie statistique.
- Pas de variable de saison : février 2005 n'existe que dans le test, et mars-avril 2005 ne sont connus que par leurs équivalents de 2004.
- Une partie du gain vient du rythme quotidien du trafic (variable `hour`), pas seulement de la correction des capteurs.
- Le meilleur modèle est choisi sur le jeu de test, ce qui donne une estimation un peu optimiste.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Scikit-learn, Streamlit, Joblib.