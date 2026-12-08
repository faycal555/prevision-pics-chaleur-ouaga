"""Service de prédiction (jalon J7) : un seul code pour construire les variables.

Les variables sont construites par src/variables.py, le MÊME module que pour l'entraînement
(fonctions construire_variables et calendrier_cible) : il ne peut pas y avoir de décalage
entre entraînement et service (« training-serving skew »).

Sécurité : un fichier joblib peut exécuter du code à la lecture. On ne charge donc que NOTRE fichier,
après avoir vérifié son empreinte SHA-256 contre models/fiche_modele.json.
"""
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import variables as v

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_MODELES = RACINE / "models"
COLONNES = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M", "PRECTOTCORR"]
# Plages physiquement plausibles pour Ouagadougou (avec marge sur 1981-2025 : T2M_MAX 23,8-44,6 ; RH2M 5,8-92,9 ; vent 0,4-4,8 ; pluie 0-140,9)
PLAGES = {"T2M": (5.0, 45.0), "T2M_MAX": (10.0, 52.0), "T2M_MIN": (0.0, 40.0),
          "RH2M": (0.0, 100.0), "WS2M": (0.0, 25.0), "PRECTOTCORR": (0.0, 500.0)}
PLAGE_PREVISION = (15.0, 50.0)     # une prévision hors de cette plage est signalée comme invraisemblable


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def valider_historique(hist):
    """Lève ValueError si l'historique est inutilisable. Retourne l'historique trié, 8 derniers jours."""
    manque = [c for c in COLONNES if c not in hist.columns]
    if manque:
        raise ValueError(f"colonnes manquantes : {manque}")
    if len(hist) < v.FENETRE_MIN:
        raise ValueError(f"il faut au moins {v.FENETRE_MIN} jours consécutifs, reçu {len(hist)}")
    hist = hist.sort_index()
    pas = np.diff(hist.index.values).astype("timedelta64[D]").astype(int)
    if not (pas == 1).all():
        raise ValueError("les dates doivent être des jours consécutifs, sans trou ni doublon")
    for c, (bas, haut) in PLAGES.items():
        if hist[c].isna().any():
            raise ValueError(f"{c} contient des valeurs manquantes")
        if not hist[c].between(bas, haut).all():
            raise ValueError(f"{c} hors de la plage plausible [{bas} ; {haut}]")
    if hist["RH2M"].max() <= 2.0:
        raise ValueError("RH2M semble saisie en fraction (0 à 1) ou en pourcentage erroné : "
                         "l'humidité doit être en % (jamais sous 5 % à Ouagadougou sur 1981-2025)")
    if (hist["T2M_MAX"] < hist["T2M_MIN"]).any():
        raise ValueError("T2M_MAX inférieure à T2M_MIN")
    return hist.tail(v.FENETRE_MIN)


def variables_pour_prediction(hist, clim, h):
    """Une ligne de variables (colonnes v.X_COLS) pour prévoir t+h à partir de l'historique jusqu'à t."""
    hist = valider_historique(hist)
    base = v.construire_variables(hist[COLONNES], clim)
    ligne = base.iloc[[-1]].copy()
    cal = v.calendrier_cible(ligne.index, clim, h)
    for c in ["clim_cible", "doy_sin", "doy_cos"]:
        ligne[c] = cal[c].values
    ligne["date_cible"] = cal["date_cible"].values
    return ligne


@dataclass
class Artefacts:
    modeles: dict          # horizon -> pipeline entraîné
    clim: np.ndarray
    seuils: dict           # horizon -> seuil d'alerte (°C)
    noms: dict             # horizon -> nom du modèle
    erreur_attendue: dict  # horizon -> MAE mesurée sur le test (J5), °C
    fiche: dict


def charger_artefacts(dossier=None):
    dossier = Path(dossier or os.environ.get("PREVISION_MODELES") or DOSSIER_MODELES)
    fiche = json.loads((dossier / "fiche_modele.json").read_text(encoding="utf-8"))
    fichier = dossier / fiche["fichier_modele"]
    if sha256(fichier) != fiche["sha256_fichier_modele"]:
        raise RuntimeError(f"{fichier.name} ne correspond pas à son empreinte : fichier modifié ou corrompu, "
                           "refus de le charger.")
    obj = joblib.load(fichier)
    perf = fiche.get("performance_test_avant_reentrainement", {})
    return Artefacts(modeles=obj["modeles"], clim=obj["clim"],
                     seuils={int(h): s for h, s in fiche["seuils_alerte_c"].items()},
                     noms={int(h): n for h, n in fiche["modeles"].items()},
                     erreur_attendue={int(h): p["mae_test"] for h, p in perf.items()}, fiche=fiche)


def prevoir(hist, art, horizons=None):
    """Prévisions J+h pour chaque horizon demandé (par défaut 1 à 7)."""
    horizons = list(horizons or v.HORIZONS)
    hist = valider_historique(hist)
    sorties = []
    for h in horizons:
        if h not in art.modeles:
            raise ValueError(f"horizon {h} non disponible")
        ligne = variables_pour_prediction(hist, art.clim, h)
        p = float(art.modeles[h].predict(ligne[v.X_COLS])[0])
        bas, haut = PLAGE_PREVISION
        sorties.append({"horizon": h, "date_cible": str(pd.Timestamp(ligne["date_cible"].iloc[0]).date()),
                        "tmax_prevue_c": round(p, 2), "seuil_alerte_c": art.seuils[h], "alerte_pic": bool(p > art.seuils[h]),
                        "erreur_moyenne_attendue_c": art.erreur_attendue.get(h), "modele": art.noms[h],
                        "plausible": bool(bas <= p <= haut)})
    return sorties
