"""Tableau de bord des prévisions 2016-2020 (tâches T16-T17) — bibliothèque standard Python, sans installation.

Ce n'est pas le prototype du J7 (src/api.py, FastAPI) : ici on consulte les prévisions déjà calculées
par src/previsions.py sur la période de validation, rangées dans la base SQLite.

Points d'accès (réponses JSON) :
  GET /api/sante                          état du service et période disponible
  GET /api/previsions/derniere            les 7 prévisions de la dernière émission
  GET /api/previsions?date=AAAA-MM-JJ     les 7 prévisions émises ce jour-là
  GET /api/alertes?depuis=AAAA-MM-JJ      les alertes émises (50 au plus)
Paramètre facultatif sur chaque point : modele=modele_j5 (par défaut) ou persistance.
  GET /                                   la page web (web/index.html, tâche T17)

Usage : python src/tableau_de_bord.py   puis ouvrir http://127.0.0.1:8050
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base_donnees as bd  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
PAGE = RACINE / "web" / "index.html"
AVERTISSEMENT = ("Outil pédagogique (projet intégrateur M1 IA) : ce n'est pas un bulletin météo officiel. "
                 "L'absence d'alerte ne garantit pas l'absence de chaleur dangereuse.")
MODELES = {"modele_j5", "persistance"}
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def lignes(rows):
    return [{k: r[k] for k in ("date_emission", "date_cible", "horizon", "tmax_predite", "seuil_pic", "alerte_pic",
                                "modele") if k in r.keys()} for r in rows]


def previsions_du_jour(con, modele, date):
    rows = con.execute("SELECT * FROM previsions WHERE modele = ? AND date_emission = ? ORDER BY horizon",
                       (modele, date)).fetchall()
    if not rows:
        return None
    return {"date_emission": date, "modele": modele, "seuil_pic": rows[0]["seuil_pic"],
            "avertissement": AVERTISSEMENT, "previsions": lignes(rows)}


def repondre(chemin, params, con):
    """Retourne (code HTTP, objet JSON). Séparé du serveur pour pouvoir le tester."""
    modele = params.get("modele", "modele_j5")
    if modele not in MODELES:
        return 400, {"erreur": f"modele inconnu ; valeurs possibles : {sorted(MODELES)}"}
    if chemin == "/api/sante":
        r = con.execute("SELECT MIN(date_emission), MAX(date_emission), COUNT(*) FROM previsions "
                        "WHERE modele = ?", (modele,)).fetchone()
        return 200, {"etat": "ok", "modele": modele, "premiere_emission": r[0], "derniere_emission": r[1],
                     "lignes": r[2]}
    if chemin == "/api/previsions/derniere":
        d = con.execute("SELECT MAX(date_emission) FROM previsions WHERE modele = ?", (modele,)).fetchone()[0]
        res = previsions_du_jour(con, modele, d) if d else None
        return (200, res) if res else (404, {"erreur": "aucune prévision en base"})
    if chemin == "/api/previsions":
        date = params.get("date", "")
        if not DATE.match(date):
            return 400, {"erreur": "paramètre date attendu au format AAAA-MM-JJ"}
        res = previsions_du_jour(con, modele, date)
        return (200, res) if res else (404, {"erreur": f"aucune prévision émise le {date}"})
    if chemin == "/api/alertes":
        depuis = params.get("depuis", "0000-01-01")
        if not DATE.match(depuis) and depuis != "0000-01-01":
            return 400, {"erreur": "paramètre depuis attendu au format AAAA-MM-JJ"}
        rows = con.execute("SELECT * FROM alertes WHERE modele = ? AND date_cible >= ? "
                           "ORDER BY date_cible, horizon LIMIT 50", (modele, depuis)).fetchall()
        return 200, {"modele": modele, "depuis": depuis, "alertes": lignes(rows)}
    return 404, {"erreur": "point d'accès inconnu"}


class Gestionnaire(BaseHTTPRequestHandler):
    def _envoyer(self, code, corps, type_contenu):
        self.send_response(code)
        self.send_header("Content-Type", type_contenu)
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._envoyer(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        params = {k: v[0] for k, v in parse_qs(url.query).items()}
        con = bd.connecter()
        try:
            code, obj = repondre(url.path, params, con)
        finally:
            con.close()
        self._envoyer(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")


def main(hote="127.0.0.1", port=8050):
    if not bd.BASE.exists():
        print("Base absente : lancer d'abord  python src/previsions.py  puis  python src/base_donnees.py")
        sys.exit(1)
    print(f"API et page web sur http://{hote}:{port}  (Ctrl+C pour arrêter)")
    ThreadingHTTPServer((hote, port), Gestionnaire).serve_forever()


if __name__ == "__main__":
    main()
