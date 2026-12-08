"""Tests de l'audit responsable (séance 9) : les sorties existent et sont cohérentes avec les prévisions du test."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
import audit


def test_equite_les_groupes_couvrent_tous_les_jours_et_l_ic_encadre_la_moyenne():
    eq = audit.equite()
    n_test = 1826
    for (h, critere), g in eq.groupby(["horizon", "critere"]):
        assert g["n_jours"].sum() == n_test, (h, critere)          # chaque jour du test est dans un groupe, une seule fois
        assert ((g["ic_bas"] <= g["mae"]) & (g["mae"] <= g["ic_haut"])).all()
    jours = eq[(eq["critere"] == "jour") & (eq["horizon"] == 3)].set_index("groupe")
    assert jours.loc["Jours de pic", "biais"] < -1.0 < jours.loc["Autres jours", "biais"]       # les pics sont sous-estimés


def test_ic_moyenne_contient_la_moyenne_et_est_reproductible():
    x = np.abs(np.random.default_rng(0).normal(size=400))
    a, b = audit.ic_moyenne(x), audit.ic_moyenne(x)
    assert a == b and a[0] < x.mean() < a[1]
