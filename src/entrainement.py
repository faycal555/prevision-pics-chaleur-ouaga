"""Entraîne et compare références et modèles (jalon J4).

Protocole : entraînement 1981-2015 (cibles <= 2015), validation 2016-2020.
Le jeu de test 2021-2025 n'est PAS utilisé ici (il le sera au J5).
Écrit : reports/journal_experiences.csv
Usage : python src/entrainement.py
"""
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, mean_absolute_error as mae, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import variables as v

RACINE = Path(__file__).resolve().parents[1]
DONNEES = RACINE / "data" / "processed" / "nasa_power_propre.csv"
JOURNAL = RACINE / "reports" / "journal_experiences.csv"
GRAINE = 42
AUTEUR = "H. Balima"


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=RACINE,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "non versionné"


def preparation(cols):
    return ColumnTransformer([("num", Pipeline([("trous", SimpleImputer(strategy="median")),
                                                ("echelle", StandardScaler())]), cols)])


def pipelines():
    """Les pipelines comparés : préparation + modèle."""
    return {
        "Ridge 3 décalages": (v.X_COLS_3LAGS, Ridge(alpha=1.0)),
        "Ridge complet": (v.X_COLS, Ridge(alpha=1.0)),
        "Forêt aléatoire": (v.X_COLS, RandomForestRegressor(n_estimators=150, min_samples_leaf=5,
                                                             max_features=0.5, n_jobs=-1, random_state=GRAINE)),
        "Gradient boosting": (v.X_COLS, HistGradientBoostingRegressor(random_state=GRAINE)),
    }


def construire_pipe(cols, modele):
    return Pipeline([("prep", preparation(cols)), ("modele", modele)])


def metriques_pic(y_vrai, y_pred, seuil):
    vrai, pred = (y_vrai > seuil).astype(int), (y_pred > seuil).astype(int)
    return {"f1": f1_score(vrai, pred, zero_division=0),
            "precision": precision_score(vrai, pred, zero_division=0),
            "rappel": recall_score(vrai, pred, zero_division=0)}


def donnees_horizon(df, clim, base, h):
    d = v.ajouter_cible(base, df, clim, h)
    return v.decouper(d)


def main():
    df = v.charger(DONNEES)
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])               # entraînement seul
    seuil = df.loc[:"2015", "T2M_MAX"].quantile(0.95)               # P95 sur l'entraînement seul
    base = v.construire_variables(df, clim)
    cv = TimeSeriesSplit(n_splits=4)
    jour, cm = date.today().isoformat(), commit()
    lignes = []

    def noter(h, modele, variables, protocole, mae_cv, sd_cv, mae_val, pic, commentaire=""):
        lignes.append({"date": jour, "auteur": AUTEUR, "commit": cm, "horizon": f"J+{h}", "modele": modele,
                       "variables": variables, "protocole": protocole,
                       "mae_cv": None if mae_cv is None else round(mae_cv, 3),
                       "ecart_type_cv": None if sd_cv is None else round(sd_cv, 3),
                       "mae_validation": round(mae_val, 3), "f1_pic_validation": round(pic["f1"], 3),
                       "precision_validation": round(pic["precision"], 3), "rappel_validation": round(pic["rappel"], 3),
                       "graine": GRAINE, "commentaire": commentaire})

    for h in v.HORIZONS:
        train, val = donnees_horizon(df, clim, base, h)
        y_tr, y_va = train["cible"], val["cible"]
        # Références : mesurées sur exactement les mêmes lignes de validation
        noter(h, "Référence : persistance", "T2M_MAX(t)", "validation 2016-2020", None, None,
              mae(y_va, val["tmax_t0"]), metriques_pic(y_va, val["tmax_t0"], seuil))
        noter(h, "Référence : climatologie", "moyenne par jour de l'année (1981-2015)", "validation 2016-2020",
              None, None, mae(y_va, val["clim_cible"]), metriques_pic(y_va, val["clim_cible"], seuil))
        # Modèles dans des pipelines : CV chronologique sur l'entraînement, puis validation 2016-2020
        for nom, (cols, modele) in pipelines().items():
            pipe = construire_pipe(cols, modele)
            sc = -cross_val_score(pipe, train[cols], y_tr, cv=cv, scoring="neg_mean_absolute_error")
            pipe.fit(train[cols], y_tr)
            pred = pipe.predict(val[cols])
            noter(h, nom, "3 décalages + jour de l'année" if cols is v.X_COLS_3LAGS else "14 variables",
                  "TimeSeriesSplit 4 plis, puis validation 2016-2020", sc.mean(), sc.std(),
                  mae(y_va, pred), metriques_pic(y_va, pred, seuil))
        # Réglage du modèle le plus prometteur : gradient boosting (grille de 8 combinaisons)
        grille = {"modele__max_depth": [3, None], "modele__learning_rate": [0.05, 0.1],
                  "modele__max_iter": [100, 300]}
        pipe = construire_pipe(v.X_COLS, HistGradientBoostingRegressor(random_state=GRAINE))
        rech = GridSearchCV(pipe, grille, cv=cv, scoring="neg_mean_absolute_error")
        rech.fit(train[v.X_COLS], y_tr)
        pred = rech.predict(val[v.X_COLS])
        sd = rech.cv_results_["std_test_score"][rech.best_index_]
        noter(h, "Gradient boosting réglé", "14 variables", f"GridSearchCV 8 combinaisons ; {rech.best_params_}",
              -rech.best_score_, sd, mae(y_va, pred), metriques_pic(y_va, pred, seuil))

    JOURNAL.parent.mkdir(exist_ok=True)
    journal = pd.DataFrame(lignes)
    # On conserve les lignes ajoutées au jalon J6 (src/amelioration.py) : relancer le J4 ne les efface pas.
    garde = pd.DataFrame()
    if JOURNAL.exists():
        ancien = pd.read_csv(JOURNAL)
        garde = ancien[ancien["commentaire"].fillna("").astype(str).str.startswith("J6")]
    pd.concat([journal, garde], ignore_index=True).to_csv(JOURNAL, index=False)
    print("seuil P95 =", round(seuil, 2), "| lignes de journal :", len(journal))
    return journal


if __name__ == "__main__":
    j = main()
    print(j.pivot(index="modele", columns="horizon", values="mae_validation").round(2).to_string())
