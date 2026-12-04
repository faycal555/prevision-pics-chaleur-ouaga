"""Vérifie que previsions.csv respecte le contrat d'interface B6 (docs/contrat_interface.md)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import previsions as p  # noqa: E402
import variables as v  # noqa: E402

_CACHE = {}


def sortie():
    if "s" not in _CACHE:
        _CACHE["s"] = p.generer(v.charger(p.DONNEES))
    return _CACHE["s"]


def test_colonnes_et_types():
    s, _ = sortie()
    assert list(s.columns) == p.COLONNES
    assert s.notna().all().all()                                   # aucune valeur manquante
    assert set(s["horizon"]) == set(range(1, 8))
    assert set(s["alerte_pic"]).issubset({0, 1})


def test_sept_horizons_par_emission():
    s, _ = sortie()
    assert (s.groupby(["modele", "date_emission"]).size() == 7).all()


def test_date_cible_egale_emission_plus_horizon():
    s, _ = sortie()
    ecart = (pd.to_datetime(s["date_cible"]) - pd.to_datetime(s["date_emission"])).dt.days
    assert (ecart == s["horizon"]).all()


def test_pas_de_test_utilise():
    s, _ = sortie()
    assert pd.to_datetime(s["date_cible"]).max() <= v.FIN_VALIDATION   # 2021-2025 réservé au J5
    assert pd.to_datetime(s["date_emission"]).min() >= p.PREMIERE_EMISSION


def test_seuil_et_alerte():
    s, p95 = sortie()
    choix = pd.read_csv(p.CHOIX).set_index("horizon")["seuil_alerte_c"]
    pers, m5 = s[s["modele"] == "persistance"], s[s["modele"] == "modele_j5"]
    assert (pers["seuil_pic"] == round(float(p95), 2)).all()                    # persistance : 95e centile
    assert (m5["seuil_pic"] == m5["horizon"].map(choix).round(2)).all()         # modèle : seuils du J5
    assert ((s["tmax_predite"] > s["seuil_pic"]).astype(int) == s["alerte_pic"]).all()
