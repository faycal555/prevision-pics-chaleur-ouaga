"""Génère data/processed/previsions.csv au format du contrat d'interface B6 (tâche T15).

Pour chaque jour d'émission t de la période de validation (2016-01-01 au 2020-12-24),
on écrit 7 lignes : une prévision de T2M_MAX pour chaque horizon J+1 à J+7.

- Modèle « ridge_complet » : Ridge sur les 14 variables de src/variables.py, retenu au J4
  (meilleur compromis précision/stabilité en validation). Entraîné sur les cibles <= 2015.
- Référence « persistance » : T2M_MAX(t+h) = T2M_MAX(t), pour comparer dans l'application.

Le jeu de test 2021-2025 n'est PAS utilisé (il servira au jalon J5).

Règle d'alerte (provisoire, J4) : alerte_pic = 1 si tmax_predite > seuil_pic.
Le seuil de décision sera réglé sur la validation au jalon J6 (risque R3 : la régression
sous-estime les pics, donc ce rappel est faible).

Usage : python src/previsions.py
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import variables as v  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
DONNEES = RACINE / "data" / "processed" / "nasa_power_propre.csv"
SORTIE = RACINE / "data" / "processed" / "previsions.csv"
COLONNES = ["date_emission", "date_cible", "horizon", "tmax_predite", "seuil_pic", "alerte_pic", "modele"]
PREMIERE_EMISSION = pd.Timestamp("2016-01-01")


def pipeline_ridge():
    prep = ColumnTransformer([("num", Pipeline([("trous", SimpleImputer(strategy="median")),
                                                ("echelle", StandardScaler())]), v.X_COLS)])
    return Pipeline([("prep", prep), ("modele", Ridge(alpha=1.0))])


def lignes(d, pred, seuil, modele, h):
    return pd.DataFrame({
        "date_emission": d.index.strftime("%Y-%m-%d"),
        "date_cible": pd.DatetimeIndex(d["date_cible"]).strftime("%Y-%m-%d"),
        "horizon": h,
        "tmax_predite": pd.Series(pred, index=d.index).round(1).values,
        "seuil_pic": round(float(seuil), 2),
        "alerte_pic": (pd.Series(pred, index=d.index) > seuil).astype(int).values,
        "modele": modele,
    })


def generer(df):
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])          # entraînement seul
    seuil = df.loc[:"2015", "T2M_MAX"].quantile(0.95)          # P95 sur l'entraînement seul
    base = v.construire_variables(df, clim)
    morceaux = []
    for h in v.HORIZONS:
        train, val = v.decouper(v.ajouter_cible(base, df, clim, h))
        val = val[val.index >= PREMIERE_EMISSION]              # émissions dans la validation
        pipe = pipeline_ridge().fit(train[v.X_COLS], train["cible"])
        morceaux.append(lignes(val, pipe.predict(val[v.X_COLS]), seuil, "ridge_complet", h))
        morceaux.append(lignes(val, val["tmax_t0"].values, seuil, "persistance", h))
    sortie = pd.concat(morceaux, ignore_index=True)
    # On ne garde que les émissions complètes (7 horizons), comme l'exige le contrat
    complet = sortie.groupby(["modele", "date_emission"])["horizon"].transform("count") == len(v.HORIZONS)
    sortie = sortie[complet].sort_values(["modele", "date_emission", "horizon"]).reset_index(drop=True)
    return sortie[COLONNES], seuil


def main():
    df = v.charger(DONNEES)
    sortie, seuil = generer(df)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    sortie.to_csv(SORTIE, index=False)
    n = sortie["date_emission"].nunique()
    print(f"seuil P95 = {seuil:.2f} °C | {len(sortie)} lignes, {n} jours d'émission "
          f"({sortie['date_emission'].min()} -> {sortie['date_emission'].max()}) -> {SORTIE.relative_to(RACINE)}")
    print(sortie.groupby("modele")["alerte_pic"].sum().rename("alertes émises").to_string())


if __name__ == "__main__":
    main()
