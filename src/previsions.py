"""Génère data/processed/previsions.csv au format du contrat d'interface B6 (tâche T15).

Pour chaque jour d'émission t de la période de validation (2016-01-01 au 2020-12-24),
on écrit 7 lignes : une prévision de T2M_MAX pour chaque horizon J+1 à J+7.

- « modele_j5 » : les modèles et seuils d'alerte retenus au J5 sur la validation
  (reports/choix_modele_seuil.csv) : gradient boosting à J+1 et J+2, Ridge sur 14 variables de J+3 à J+7.
  Ce sont les mêmes modèles que ceux du prototype (src/entrainer.py) : entraînés sur les cibles <= 2015.
- « persistance » : T2M_MAX(t+h) = T2M_MAX(t), alerte au-dessus du 95e centile (40,94 °C).

La colonne seuil_pic contient le seuil d'ALERTE utilisé pour la ligne (il dépend de l'horizon pour modele_j5).
Le jeu de test 2021-2025 n'est pas utilisé.

Usage : python src/previsions.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entrainement as e  # noqa: E402
import variables as v  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
DONNEES = RACINE / "data" / "processed" / "nasa_power_propre.csv"
CHOIX = RACINE / "reports" / "choix_modele_seuil.csv"
SORTIE = RACINE / "data" / "processed" / "previsions.csv"
COLONNES = ["date_emission", "date_cible", "horizon", "tmax_predite", "seuil_pic", "alerte_pic", "modele"]
PREMIERE_EMISSION = pd.Timestamp("2016-01-01")


def lignes(d, pred, seuil, modele, h):
    pred = pd.Series(pred, index=d.index).round(1)
    return pd.DataFrame({
        "date_emission": d.index.strftime("%Y-%m-%d"),
        "date_cible": pd.DatetimeIndex(d["date_cible"]).strftime("%Y-%m-%d"),
        "horizon": h,
        "tmax_predite": pred.values,
        "seuil_pic": round(float(seuil), 2),
        "alerte_pic": (pred > seuil).astype(int).values,
        "modele": modele,
    })


def generer(df):
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])          # entraînement seul
    p95 = df.loc[:"2015", "T2M_MAX"].quantile(0.95)            # définition du pic, entraînement seul
    choix = pd.read_csv(CHOIX).set_index("horizon")
    base = v.construire_variables(df, clim)
    morceaux = []
    for h in v.HORIZONS:
        train, val = v.decouper(v.ajouter_cible(base, df, clim, h))
        val = val[val.index >= PREMIERE_EMISSION]              # émissions dans la validation
        nom, seuil = choix.loc[h, "modele_retenu"], float(choix.loc[h, "seuil_alerte_c"])
        cols, modele = e.pipelines()[nom]                      # même pipeline et même graine que src/entrainer.py
        pipe = e.construire_pipe(cols, modele).fit(train[cols], train["cible"])
        morceaux.append(lignes(val, pipe.predict(val[cols]), seuil, "modele_j5", h))
        morceaux.append(lignes(val, val["tmax_t0"].values, p95, "persistance", h))
    sortie = pd.concat(morceaux, ignore_index=True)
    # On ne garde que les émissions complètes (7 horizons), comme l'exige le contrat
    complet = sortie.groupby(["modele", "date_emission"])["horizon"].transform("count") == len(v.HORIZONS)
    sortie = sortie[complet].sort_values(["modele", "date_emission", "horizon"]).reset_index(drop=True)
    return sortie[COLONNES], p95


def main():
    df = v.charger(DONNEES)
    sortie, p95 = generer(df)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    sortie.to_csv(SORTIE, index=False)
    n = sortie["date_emission"].nunique()
    print(f"pic : T2M_MAX > {p95:.2f} °C | {len(sortie)} lignes, {n} jours d'émission "
          f"({sortie['date_emission'].min()} -> {sortie['date_emission'].max()}) -> {SORTIE.relative_to(RACINE)}")
    print(sortie.groupby("modele")["alerte_pic"].sum().rename("alertes émises").to_string())


if __name__ == "__main__":
    main()
