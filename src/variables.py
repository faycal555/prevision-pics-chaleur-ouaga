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


def calendrier_cible(index, clim, h):
    """Colonnes qui ne dépendent que du CALENDRIER du jour visé t+h (connues à l'avance).

    Partagée par l'entraînement (ajouter_cible) et par le service de prédiction (src/prevision.py) :
    une seule définition, donc aucun écart possible entre entraînement et service.
    """
    date_cible = pd.DatetimeIndex(index) + pd.Timedelta(days=h)
    doy = _doy(date_cible)
    return pd.DataFrame({"clim_cible": clim[doy], "doy_sin": np.sin(2 * np.pi * doy / 365),
                         "doy_cos": np.cos(2 * np.pi * doy / 365), "date_cible": date_cible}, index=index)


def ajouter_cible(base, df, clim, h):
    """Ajoute, pour l'horizon h, les colonnes dépendant du jour visé et la cible."""
    d = base.copy()
    cal = calendrier_cible(d.index, clim, h)
    for c in cal.columns:
        d[c] = cal[c].values
    d["cible"] = df["T2M_MAX"].shift(-h)
    return d.dropna(subset=["cible", "tmax_t-2", "moy_7j", "var_7j"])


def decouper(d):
    """Entraînement : cibles <= 2015 ; validation : cibles 2016-2020. Le test est exclu."""
    train = d[d["date_cible"] <= FIN_ENTRAINEMENT]
    val = d[(d["date_cible"] >= DEBUT_VALIDATION) & (d["date_cible"] <= FIN_VALIDATION)]
    return train, val


# ---------------------------------------------------------------------------
# Jalon J6 : variables supplémentaires, motivées par l'analyse d'erreurs du J5
# ---------------------------------------------------------------------------
# Constats du J5 : (1) les plus grosses erreurs sont des surestimations de 6 à 9 °C en mai-juillet,
# les jours de pluie ; (2) les jours de pic sont sous-estimés de 1,2 à 2,4 °C.
# Hypothèses : un changement récent de l'humidité et de la pluie annonce la rupture ;
# l'amplitude et le maximum récent décrivent mieux l'accumulation de chaleur.
# Toutes les variables utilisent au plus 8 jours d'historique (t-7 à t) : l'API du J7 n'a donc
# besoin que de 8 jours d'observations, et les variables sont recalculées à l'identique.
FENETRE_MIN = 8            # nombre de jours d'historique nécessaires pour construire les variables
CAP_JOURS_SANS_PLUIE = 7   # plafonné à 7 : on ne sait pas distinguer plus avec 8 jours d'historique

VARIABLES_V2 = {
    "amplitude_t0": ("T2M_MAX − T2M_MIN du jour t", "fin du jour t"),
    "tmax_var_3j": ("T2M_MAX(t) − T2M_MAX(t−3)", "fin du jour t"),
    "tmax_max_7j": ("Maximum de T2M_MAX sur les 7 derniers jours", "fin du jour t"),
    "rh_var_3j": ("RH2M(t) − RH2M(t−3) : l'air s'humidifie ou se dessèche", "fin du jour t"),
    "rh_moy_3j": ("Moyenne de RH2M sur 3 jours", "fin du jour t"),
    "pluie_cum_3j": ("Cumul de pluie sur 3 jours (mm)", "fin du jour t"),
    "pluie_cum_7j": ("Cumul de pluie sur 7 jours (mm)", "fin du jour t"),
    "jours_sans_pluie": ("Jours écoulés depuis la dernière pluie ≥ 1 mm (plafonné à 7)", "fin du jour t"),
    "ws_moy_3j": ("Moyenne de WS2M sur 3 jours", "fin du jour t"),
}
X_COLS_V2 = X_COLS + list(VARIABLES_V2)
COLS_CALENDRIER = ["clim_cible", "doy_sin", "doy_cos"]      # ajoutées avec la cible (jour visé)
COLS_HISTORIQUE_V2 = [c for c in X_COLS_V2 if c not in COLS_CALENDRIER]


def _jours_sans_pluie(pluie, seuil=1.0, cap=CAP_JOURS_SANS_PLUIE):
    """Nombre de jours depuis la dernière pluie >= seuil, à partir du passé seulement."""
    positions = np.arange(len(pluie), dtype=float)
    derniere = pd.Series(np.where(pluie.values >= seuil, positions, np.nan), index=pluie.index).ffill()
    depuis = pd.Series(positions, index=pluie.index) - derniere
    return depuis.fillna(cap).clip(upper=cap)


def construire_variables_v2(df, clim):
    """Variables du J4 + variables du J6. Fenêtres arrière uniquement (aucun futur)."""
    out = construire_variables(df, clim)
    tmax, rh, pluie = df["T2M_MAX"], df["RH2M"], df["PRECTOTCORR"]
    out["amplitude_t0"] = df["T2M_MAX"] - df["T2M_MIN"]
    out["tmax_var_3j"] = tmax - tmax.shift(3)
    out["tmax_max_7j"] = tmax.rolling(7).max()
    out["rh_var_3j"] = rh - rh.shift(3)
    out["rh_moy_3j"] = rh.rolling(3).mean()
    out["pluie_cum_3j"] = pluie.rolling(3).sum()
    out["pluie_cum_7j"] = pluie.rolling(7).sum()
    out["jours_sans_pluie"] = _jours_sans_pluie(pluie)
    out["ws_moy_3j"] = df["WS2M"].rolling(3).mean()
    return out
