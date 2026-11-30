"""Base de données des prévisions et des alertes émises (tâche T16).

SQLite (fichier unique, sans serveur) : data/processed/bangre.sqlite (non versionné, voir .gitignore).
Deux tables :
  - previsions : toutes les lignes de previsions.csv (contrat B6) ;
  - alertes    : les prévisions avec alerte_pic = 1, c'est-à-dire les alertes « émises ».

Usage : python src/base_donnees.py      (recharge la base à partir de previsions.csv)
"""
import csv
import sqlite3
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
CSV = RACINE / "data" / "processed" / "previsions.csv"
BASE = RACINE / "data" / "processed" / "bangre.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS previsions (
    id            INTEGER PRIMARY KEY,
    date_emission TEXT    NOT NULL,              -- AAAA-MM-JJ, soir du jour J
    date_cible    TEXT    NOT NULL,              -- date_emission + horizon
    horizon       INTEGER NOT NULL CHECK (horizon BETWEEN 1 AND 7),
    tmax_predite  REAL    NOT NULL,              -- °C
    seuil_pic     REAL    NOT NULL,              -- °C, P95 de 1981-2015
    alerte_pic    INTEGER NOT NULL CHECK (alerte_pic IN (0, 1)),
    modele        TEXT    NOT NULL,
    UNIQUE (modele, date_emission, horizon)
);
CREATE INDEX IF NOT EXISTS idx_prev_emission ON previsions (modele, date_emission);

CREATE TABLE IF NOT EXISTS alertes (
    id            INTEGER PRIMARY KEY,
    prevision_id  INTEGER NOT NULL REFERENCES previsions (id),
    date_emission TEXT    NOT NULL,
    date_cible    TEXT    NOT NULL,
    horizon       INTEGER NOT NULL,
    tmax_predite  REAL    NOT NULL,
    seuil_pic     REAL    NOT NULL,
    modele        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alertes_cible ON alertes (modele, date_cible);
"""


def connecter(chemin=BASE):
    con = sqlite3.connect(chemin)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def charger_csv(con, chemin_csv=CSV):
    """Remplace le contenu des deux tables par celui de previsions.csv. Retourne (prévisions, alertes)."""
    with open(chemin_csv, encoding="utf-8", newline="") as f:
        lignes = [(r["date_emission"], r["date_cible"], int(r["horizon"]), float(r["tmax_predite"]),
                   float(r["seuil_pic"]), int(r["alerte_pic"]), r["modele"]) for r in csv.DictReader(f)]
    with con:
        con.execute("DELETE FROM alertes")
        con.execute("DELETE FROM previsions")
        con.executemany("INSERT INTO previsions (date_emission, date_cible, horizon, tmax_predite, "
                        "seuil_pic, alerte_pic, modele) VALUES (?, ?, ?, ?, ?, ?, ?)", lignes)
        con.execute("INSERT INTO alertes (prevision_id, date_emission, date_cible, horizon, tmax_predite, "
                    "seuil_pic, modele) SELECT id, date_emission, date_cible, horizon, tmax_predite, "
                    "seuil_pic, modele FROM previsions WHERE alerte_pic = 1")
    n_prev = con.execute("SELECT COUNT(*) FROM previsions").fetchone()[0]
    n_al = con.execute("SELECT COUNT(*) FROM alertes").fetchone()[0]
    return n_prev, n_al


def main():
    con = connecter()
    n_prev, n_al = charger_csv(con)
    print(f"{n_prev} prévisions et {n_al} alertes chargées dans {BASE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
