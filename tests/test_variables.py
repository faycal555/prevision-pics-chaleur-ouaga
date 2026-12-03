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

def test_variables_v2_sans_futur_et_fenetre_de_8_jours():
    """Les variables du J6 ne changent pas si on coupe le futur, ni si on ne garde que 8 jours d'historique."""
    df = v.charger(CHEMIN)
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])
    complet = v.construire_variables_v2(df, clim)
    for t in [pd.Timestamp("2018-05-10"), pd.Timestamp("2022-04-16"), pd.Timestamp("2025-12-31")]:
        coupe = v.construire_variables_v2(df.loc[:t], clim)
        fenetre = v.construire_variables_v2(df.loc[:t].tail(v.FENETRE_MIN), clim)
        cols = v.COLS_HISTORIQUE_V2
        a = complet.loc[t, cols].values.astype(float)
        assert np.allclose(a, coupe.loc[t, cols].values.astype(float), equal_nan=True)
        assert np.allclose(a, fenetre.loc[t, cols].values.astype(float), equal_nan=True)


def test_v2_ne_change_pas_les_lignes_utilisables():
    """Les nouvelles variables ne retirent aucune ligne d'entraînement : la comparaison J5/J6 est à armes égales."""
    df = v.charger(CHEMIN)
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])
    for h in (1, 7):
        d1 = v.ajouter_cible(v.construire_variables(df, clim), df, clim, h)
        d2 = v.ajouter_cible(v.construire_variables_v2(df, clim), df, clim, h)
        assert d1.index.equals(d2.index)
        assert d2[v.X_COLS_V2].isna().sum().sum() == 0
