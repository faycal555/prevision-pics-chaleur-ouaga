"""Construction des variables et des cibles (jalon J4).

Règle d'or : chaque variable est connue au moment de la prédiction, c'est-à-dire
à la fin du jour t. Aucune moyenne centrée, aucun calcul sur le futur.
La climatologie est calculée UNIQUEMENT sur l'entraînement (1981-2015).
"""
import numpy as np
import pandas as pd

HORIZONS = list(range(1, 8))                      # J+1 ... J+7
FIN_ENTRAINEMENT = pd.Timestamp("2015-12-31")
DEBUT_VALIDATION = pd.Timestamp("2016-01-01")
FIN_VALIDATION = pd.Timestamp("2020-12-31")      # le test (2021-2025) n'est PAS utilisé au J4

# Dictionnaire des variables : (définition, connue à quel moment)
VARIABLES = {
    "tmax_t0": ("T2M_MAX du jour t", "fin du jour t"),
    "tmax_t-1": ("T2M_MAX du jour t-1", "fin du jour t"),
    "tmax_t-2": ("T2M_MAX du jour t-2", "fin du jour t"),
    "tmin_t0": ("T2M_MIN du jour t", "fin du jour t"),
    "t2m_t0": ("T2M du jour t", "fin du jour t"),
    "rh_t0": ("RH2M du jour t", "fin du jour t"),
    "ws_t0": ("WS2M du jour t", "fin du jour t"),
    "pluie_t0": ("PRECTOTCORR du jour t", "fin du jour t"),
    "moy_7j": ("Moyenne de T2M_MAX sur les 7 derniers jours (t-6 à t)", "fin du jour t"),
    "var_7j": ("T2M_MAX(t) moins T2M_MAX(t-7)", "fin du jour t"),
    "anom_t0": ("T2M_MAX(t) moins la climatologie du jour t", "fin du jour t (climatologie d'entraînement)"),
    "clim_cible": ("Climatologie de T2M_MAX au jour visé t+h", "connue à l'avance (calendrier, entraînement)"),
    "doy_sin": ("sin(2π × jour de l'année du jour visé / 365)", "connue à l'avance (calendrier)"),
    "doy_cos": ("cos(2π × jour de l'année du jour visé / 365)", "connue à l'avance (calendrier)"),
}
X_COLS = list(VARIABLES)
X_COLS_3LAGS = ["tmax_t0", "tmax_t-1", "tmax_t-2", "doy_sin", "doy_cos"]


def _doy(dates):
    """Jour de l'année ramené à 1..365 (le 29 février décale d'un jour : négligeable)."""
    return np.minimum(pd.DatetimeIndex(dates).dayofyear.values, 365)


def climatologie(tmax_entrainement, fenetre=15):
    """Moyenne de T2M_MAX par jour de l'année, lissée sur `fenetre` jours (circulaire).

    À calculer sur l'entraînement seul. Retourne un tableau indexé par jour 1..365 (case 0 inutilisée).
    """
    s = tmax_entrainement.copy()
    moy = s.groupby(_doy(s.index)).mean().reindex(range(1, 366))
    v = moy.interpolate(limit_direction="both").values
    k = fenetre // 2
    etendu = np.concatenate([v[-k:], v, v[:k]])
    lisse = np.convolve(etendu, np.ones(fenetre) / fenetre, mode="valid")
    return np.concatenate([[np.nan], lisse])


def charger(chemin):
    df = pd.read_csv(chemin, parse_dates=["date"]).set_index("date").sort_index()
    return df[["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M", "PRECTOTCORR"]]


def construire_variables(df, clim, horizons=HORIZONS):
    """Retourne un tableau indexé par la date t : variables + cibles y_h{h} + dates visées.

    Tout est calculé avec des décalages vers le PASSÉ (shift positif, fenêtre arrière).
    Les cibles utilisent shift(-h) : elles ne sont jamais des variables.
    """
    tmax = df["T2M_MAX"]
    out = pd.DataFrame(index=df.index)
    out["tmax_t0"] = tmax
    out["tmax_t-1"] = tmax.shift(1)
    out["tmax_t-2"] = tmax.shift(2)
    out["tmin_t0"] = df["T2M_MIN"]
    out["t2m_t0"] = df["T2M"]
    out["rh_t0"] = df["RH2M"]
    out["ws_t0"] = df["WS2M"]
    out["pluie_t0"] = df["PRECTOTCORR"]
    out["moy_7j"] = tmax.rolling(7).mean()                 # fenêtre arrière uniquement
    out["var_7j"] = tmax - tmax.shift(7)
    out["anom_t0"] = tmax - clim[_doy(df.index)]
    return out


def ajouter_cible(base, df, clim, h):
    """Ajoute, pour l'horizon h, les colonnes dépendant du jour visé et la cible."""
    d = base.copy()
    date_cible = d.index + pd.Timedelta(days=h)
    doy = _doy(date_cible)
    d["clim_cible"] = clim[doy]
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365)
    d["date_cible"] = date_cible
    d["cible"] = df["T2M_MAX"].shift(-h)
    return d.dropna(subset=["cible", "tmax_t-2", "moy_7j", "var_7j"])


def decouper(d):
    """Entraînement : cibles <= 2015 ; validation : cibles 2016-2020. Le test est exclu."""
    train = d[d["date_cible"] <= FIN_ENTRAINEMENT]
    val = d[(d["date_cible"] >= DEBUT_VALIDATION) & (d["date_cible"] <= FIN_VALIDATION)]
    return train, val
