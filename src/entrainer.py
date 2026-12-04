"""Recrée les modèles du prototype et leur fiche (jalon J7).

Usage :
  python src/entrainer.py                         # entraîne sur les cibles <= 2015 (= les modèles du J5)
  python src/entrainer.py --jusqua 2025-12-31     # réentraînement sur toutes les données disponibles
  python src/entrainer.py --sortie /tmp/modeles   # autre dossier de sortie

Par défaut (--jusqua 2015-12-31) le modèle est identique à celui évalué au J5 : l'erreur annoncée dans la
fiche (mesurée sur le test 2021-2025) est donc celle du modèle livré. Après un réentraînement sur des données
plus récentes, cette performance n'est plus celle du nouveau modèle : il faut la remesurer sur des données
jamais vues (par exemple le lot 2026).

Le climat de référence et le seuil de pic restent calculés sur 1981-2015 (définition du projet).
Modèles et seuils d'alerte : ceux retenus au J5 sur la validation (reports/choix_modele_seuil.csv).
"""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entrainement as e
import variables as v
from prevision import DOSSIER_MODELES, RACINE, sha256

CHOIX = RACINE / "reports" / "choix_modele_seuil.csv"
PRED_TEST = RACINE / "reports" / "predictions_test.csv"
NOM_FICHIER = "modeles.joblib"


def performance_test():
    """Performance du modèle du J5 sur le test, lue dans predictions_test.csv (rien n'est réentraîné ici)."""
    if not PRED_TEST.exists():
        return {}
    p = pd.read_csv(PRED_TEST)
    choix = pd.read_csv(CHOIX).set_index("horizon")
    df = v.charger(e.DONNEES)
    p95 = float(df.loc[:"2015", "T2M_MAX"].quantile(0.95))
    sortie = {}
    for h, g in p.groupby("horizon"):
        mae_m = float(np.mean(np.abs(g["pred_modele"] - g["y_vrai"])))
        mae_p = float(np.mean(np.abs(g["pred_persistance"] - g["y_vrai"])))
        mae_c = float(np.mean(np.abs(g["pred_climatologie"] - g["y_vrai"])))
        ref = min(mae_p, mae_c)
        vrai = (g["y_vrai"] > p95).values
        alerte = (g["pred_modele"] > choix.loc[h, "seuil_alerte_c"]).values
        tp = int((vrai & alerte).sum()); fp = int((~vrai & alerte).sum()); fn = int((vrai & ~alerte).sum())
        sortie[str(h)] = {"mae_test": round(mae_m, 3), "mae_meilleure_reference": round(ref, 3),
                          "gain_vs_reference_pct": round(100 * (1 - mae_m / ref), 1),
                          "precision_pic": round(tp / max(tp + fp, 1), 3), "rappel_pic": round(tp / max(tp + fn, 1), 3),
                          "f1_pic": round(2 * tp / max(2 * tp + fp + fn, 1), 3), "n_jours_test": int(len(g))}
    return sortie


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=RACINE, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "non versionné"


def main(jusqua="2015-12-31", sortie=None):
    sortie = Path(sortie or DOSSIER_MODELES); sortie.mkdir(parents=True, exist_ok=True)
    jusqua = pd.Timestamp(jusqua)
    df = v.charger(e.DONNEES)
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])            # défini sur 1981-2015, jamais sur le futur
    p95 = float(df.loc[:"2015", "T2M_MAX"].quantile(0.95))
    base = v.construire_variables(df, clim)
    choix = pd.read_csv(CHOIX).set_index("horizon")
    modeles, noms, seuils = {}, {}, {}
    for h in v.HORIZONS:
        d = v.ajouter_cible(base, df, clim, h)
        train = d[d["date_cible"] <= jusqua]
        nom = choix.loc[h, "modele_retenu"]
        cols, modele = e.pipelines()[nom]                          # graine fixée dans entrainement.py (42)
        modeles[h] = e.construire_pipe(cols, modele).fit(train[cols], train["cible"])
        noms[h], seuils[h] = nom, float(choix.loc[h, "seuil_alerte_c"])
    fichier = sortie / NOM_FICHIER
    joblib.dump({"modeles": modeles, "clim": clim}, fichier)
    fiche = {
        "tache": "Prévoir la température maximale quotidienne T2M_MAX à Ouagadougou à J+1…J+7, et signaler les jours de pic (> P95 de 1981-2015).",
        "avertissement": "Outil pédagogique, pas un bulletin météo officiel. Valide pour ce point de réanalyse NASA POWER seulement.",
        "donnees": {"fichier": str(e.DONNEES.relative_to(RACINE)).replace("\\", "/"), "sha256": sha256(e.DONNEES),
                    "periode": f"{df.index.min().date()} → {df.index.max().date()}", "n_jours": int(len(df))},
        "entrainement": {"cibles_jusqu_au": str(jusqua.date()), "climatologie_sur": "1981-2015", "seuil_pic_c": round(p95, 2),
                         "date_creation": datetime.now(timezone.utc).isoformat(timespec="seconds"), "graine": e.GRAINE, "commit": commit()},
        "modeles": {str(h): noms[h] for h in v.HORIZONS},
        "seuils_alerte_c": {str(h): seuils[h] for h in v.HORIZONS},
        "variables": v.X_COLS,
        "historique_necessaire_jours": v.FENETRE_MIN,
        "performance_test_avant_reentrainement": performance_test(),
        "note_performance": ("Mesurée une seule fois sur le test 2021-2025 au jalon J5, avec des modèles entraînés sur les cibles ≤ 2015. "
                             "Elle ne s'applique au modèle livré que si cibles_jusqu_au = 2015-12-31."),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
        "fichier_modele": NOM_FICHIER, "sha256_fichier_modele": sha256(fichier),
        "securite": "Fichier joblib : ne jamais charger un fichier d'origine inconnue ; le service vérifie l'empreinte avant lecture. "
                    "Un fichier créé avec d'autres versions de scikit-learn peut échouer ou donner d'autres résultats.",
        "limites": ["Un seul point de réanalyse, pas une station.", "Le seuil de pic est figé sur 1981-2015 alors que la part de pics augmente (5,0 % → 7,4 % → 8,0 %).",
                    "Au-delà de J+3 le gain sur la climatologie est faible (voir performance_test…).",
                    "Les pics sont sous-estimés de 1 à 2,4 °C en moyenne."],
        "donnees_personnelles": "aucune",
    }
    (sortie / "fiche_modele.json").write_text(json.dumps(fiche, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Modèles écrits dans {sortie} ({fichier.stat().st_size / 1024:.0f} Ko), cibles jusqu'au {jusqua.date()}")
    return fiche


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jusqua", default="2015-12-31"); ap.add_argument("--sortie", default=None)
    a = ap.parse_args(); main(a.jusqua, a.sortie)
