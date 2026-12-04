"""Tests de la base de données (T16) et de l'API (T16), sans lancer de serveur."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tableau_de_bord as api  # noqa: E402
import base_donnees as bd  # noqa: E402

ENTETE = ["date_emission", "date_cible", "horizon", "tmax_predite", "seuil_pic", "alerte_pic", "modele"]


def base_exemple(tmp_path):
    """Une petite base : 2 jours d'émission × 7 horizons, deux alertes le 2e jour."""
    chemin_csv = tmp_path / "previsions.csv"
    with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ENTETE)
        for j, emission in enumerate(["2020-04-01", "2020-04-02"]):
            for h in range(1, 8):
                t = 41.5 if (j == 1 and h <= 2) else 39.0   # pics seulement J+1 et J+2 du 2e jour
                w.writerow([emission, f"2020-04-{1 + j + h:02d}", h, t, 40.94, int(t > 40.94), "modele_j5"])
    con = bd.connecter(tmp_path / "test.sqlite")
    return con, bd.charger_csv(con, chemin_csv)


def test_chargement_et_alertes(tmp_path):
    con, (n_prev, n_al) = base_exemple(tmp_path)
    assert (n_prev, n_al) == (14, 2)


def test_derniere_emission(tmp_path):
    con, _ = base_exemple(tmp_path)
    code, r = api.repondre("/api/previsions/derniere", {}, con)
    assert code == 200 and r["date_emission"] == "2020-04-02"
    assert [p["horizon"] for p in r["previsions"]] == list(range(1, 8))
    assert "pas un bulletin météo officiel" in r["avertissement"]


def test_erreurs(tmp_path):
    con, _ = base_exemple(tmp_path)
    assert api.repondre("/api/previsions", {"date": "abc"}, con)[0] == 400
    assert api.repondre("/api/previsions", {"date": "2023-04-01"}, con)[0] == 404
    assert api.repondre("/api/previsions/derniere", {"modele": "lstm"}, con)[0] == 400
    assert api.repondre("/api/inconnu", {}, con)[0] == 404


def test_alertes_depuis(tmp_path):
    con, _ = base_exemple(tmp_path)
    code, r = api.repondre("/api/alertes", {"depuis": "2020-04-01"}, con)
    assert code == 200 and len(r["alertes"]) == 2
    assert all(a["tmax_predite"] > a["seuil_pic"] for a in r["alertes"])
