"""Test d'absence de fuite : une variable du jour t ne change pas si on supprime le futur."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import variables as v

CHEMIN = Path(__file__).resolve().parents[1] / "data" / "processed" / "nasa_power_propre.csv"


def test_pas_de_futur_dans_les_variables():
    df = v.charger(CHEMIN)
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])
    complet = v.construire_variables(df, clim)
    t = pd.Timestamp("2018-05-10")
    tronque = v.construire_variables(df.loc[:t], clim)       # on coupe tout ce qui suit t
    a, b = complet.loc[t], tronque.loc[t]
    assert np.allclose(a.values.astype(float), b.values.astype(float), equal_nan=True)


def test_cibles_et_decoupage():
    df = v.charger(CHEMIN)
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])
    base = v.construire_variables(df, clim)
    for h in v.HORIZONS:
        d = v.ajouter_cible(base, df, clim, h)
        train, val = v.decouper(d)
        assert train["date_cible"].max() <= v.FIN_ENTRAINEMENT
        assert val["date_cible"].min() >= v.DEBUT_VALIDATION
        assert val["date_cible"].max() <= v.FIN_VALIDATION          # aucune ligne de test
        assert (d["cible"] == df["T2M_MAX"].reindex(d["date_cible"]).values).all()


def test_climatologie_ne_depend_que_de_lentrainement():
    df = v.charger(CHEMIN)
    c1 = v.climatologie(df.loc[:"2015", "T2M_MAX"])
    df2 = df.copy(); df2.loc["2016":, "T2M_MAX"] += 50            # on abîme validation et test
    c2 = v.climatologie(df2.loc[:"2015", "T2M_MAX"])
    assert np.allclose(c1, c2, equal_nan=True)
