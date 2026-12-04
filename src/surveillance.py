"""Surveillance du modèle en service (jalon J7).

Compare les prévisions journalisées par l'API (logs/requetes.csv) aux valeurs observées ensuite
(un fichier au format du jeu de données, par exemple un nouveau téléchargement NASA POWER).
Alerte si l'erreur moyenne récente dépasse DEUX FOIS l'erreur attendue de la fiche (seuil fixé à l'avance).

Usage : python src/surveillance.py data/processed/nasa_power_propre.csv [logs/requetes.csv]
"""
import json
import sys
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
FACTEUR_ALERTE = 2.0


def evaluer(logs, observe, fiche):
    """Retourne un tableau par horizon : n, MAE observée, MAE attendue, statut."""
    p = pd.read_csv(logs, parse_dates=["date_cible"]).drop_duplicates(["derniere_date", "horizon"], keep="last")
    m = p.merge(observe["T2M_MAX"].rename("tmax_observee"), left_on="date_cible", right_index=True, how="inner")
    m["err"] = (m["tmax_prevue_c"] - m["tmax_observee"]).abs()
    lignes = []
    for h, g in m.groupby("horizon"):
        attendu = fiche["performance_test_avant_reentrainement"][str(h)]["mae_test"]
        mae = g["err"].mean()
        lignes.append({"horizon": h, "n": len(g), "mae_observee": round(mae, 3), "mae_attendue": attendu,
                       "statut": "ALERTE : réentraîner / enquêter" if mae > FACTEUR_ALERTE * attendu else "ok"})
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    obs = pd.read_csv(sys.argv[1], parse_dates=["date"]).set_index("date")
    logs = Path(sys.argv[2]) if len(sys.argv) > 2 else RACINE / "logs" / "requetes.csv"
    fiche = json.loads((RACINE / "models" / "fiche_modele.json").read_text(encoding="utf-8"))
    print(evaluer(logs, obs, fiche).to_string(index=False))
