"""Audit responsable du modèle (séance 9) : équité par sous-groupe, explicabilité, robustesse, coût.

Usage : python src/audit.py        (depuis la racine du dépôt ; ~2 min)
Écrit : reports/audit/*.csv et reports/figures/fig_j9_*.png

Règles de l'audit :
- Le jeu de test 2021-2025 a déjà servi une fois (J5). L'équité lit les prévisions DÉJÀ produites
  (reports/predictions_test.csv) : on décrit, on ne choisit rien sur le test.
- L'explicabilité et la robustesse utilisent la VALIDATION 2016-2020 : le test n'est pas rouvert.
- Modèles = ceux du prototype (models/), entraînés sur les cibles <= 2015.
"""
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entrainement as e
import evaluation as ev
import prevision as pv
import variables as v

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "reports" / "audit"
FIG = RACINE / "reports" / "figures"
GRAINE = 42
PUISSANCE_W = 45          # ordinateur portable ordinaire (hypothèse de l'atelier)
BLEU, ROUGE, VERT, GRIS = "#1F4E79", "#C0392B", "#1ABC9C", "#7F8C8D"

SAISONS = {12: "Harmattan (déc-fév)", 1: "Harmattan (déc-fév)", 2: "Harmattan (déc-fév)",
           3: "Saison chaude (mar-mai)", 4: "Saison chaude (mar-mai)", 5: "Saison chaude (mar-mai)",
           6: "Saison des pluies (juin-sept)", 7: "Saison des pluies (juin-sept)", 8: "Saison des pluies (juin-sept)",
           9: "Saison des pluies (juin-sept)", 10: "Après-pluies (oct-nov)", 11: "Après-pluies (oct-nov)"}
ORDRE_SAISONS = ["Harmattan (déc-fév)", "Saison chaude (mar-mai)", "Saison des pluies (juin-sept)", "Après-pluies (oct-nov)"]


def ic_moyenne(x, longueur=30, n_tirages=2000):
    """IC 95 % de la moyenne par bootstrap par blocs de 30 lignes consécutives (comme au J5)."""
    x = np.asarray(x, dtype=float)
    if len(x) < longueur:
        longueur = max(len(x) // 3, 1)
    idx = ev.indices_blocs(len(x), longueur=longueur, n_tirages=n_tirages, graine=GRAINE)
    bas, haut = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return bas, haut


def equite():
    """MAE, biais et gain sur la meilleure référence, par saison, par année et jours de pic / hors pic."""
    p = pd.read_csv(ev.PRED_TEST, parse_dates=["date", "date_cible"])
    p95 = float(v.charger(e.DONNEES).loc[:"2015", "T2M_MAX"].quantile(0.95))
    p["saison"] = p["date_cible"].dt.month.map(SAISONS)
    p["annee"] = p["date_cible"].dt.year.astype(str)
    p["jour"] = np.where(p["y_vrai"] > p95, "Jours de pic", "Autres jours")
    p["err"] = p["pred_modele"] - p["y_vrai"]
    p["abs_m"] = p["err"].abs()
    p["abs_p"] = (p["pred_persistance"] - p["y_vrai"]).abs()
    p["abs_c"] = (p["pred_climatologie"] - p["y_vrai"]).abs()
    lignes = []
    for h, gh in p.groupby("horizon"):
        gh = gh.sort_values("date_cible")
        for critere in ["saison", "annee", "jour"]:
            for nom, g in gh.groupby(critere):
                bas, haut = ic_moyenne(g["abs_m"])
                ref = min(g["abs_p"].mean(), g["abs_c"].mean())
                lignes.append({"horizon": h, "critere": critere, "groupe": nom, "n_jours": len(g),
                               "mae": g["abs_m"].mean(), "ic_bas": bas, "ic_haut": haut, "biais": g["err"].mean(),
                               "mae_persistance": g["abs_p"].mean(), "mae_climatologie": g["abs_c"].mean(),
                               "gain_vs_meilleure_ref_pct": 100 * (1 - g["abs_m"].mean() / ref)})
    return pd.DataFrame(lignes)


GROUPES_VARIABLES = {
    "Saison du jour visé (climatologie, sin, cos)": ["clim_cible", "doy_sin", "doy_cos"],
    "Températures maximales récentes (t, t-1, t-2, moy. 7 j, var. 7 j, écart au climat)": ["tmax_t0", "tmax_t-1", "tmax_t-2", "moy_7j", "var_7j", "anom_t0"],
    "Température minimale et moyenne du jour": ["tmin_t0", "t2m_t0"],
    "Humidité du jour": ["rh_t0"],
    "Vent du jour": ["ws_t0"],
    "Pluie du jour": ["pluie_t0"],
}


def explicabilite(art, df, clim, base, repetitions=30):
    """Importance par permutation GROUPÉE (les variables qui se ressemblent sont mélangées ensemble) sur la validation."""
    rng = np.random.default_rng(GRAINE)
    lignes, coefs = [], []
    for h in [1, 3, 7]:
        d = v.ajouter_cible(base, df, clim, h)
        _, val = v.decouper(d)
        X, y = val[v.X_COLS], val["cible"].to_numpy()
        modele = art.modeles[h]
        ref = np.abs(modele.predict(X) - y).mean()
        for nom, cols in GROUPES_VARIABLES.items():
            hausses = []
            for _ in range(repetitions):
                Xp = X.copy()
                perm = rng.permutation(len(X))
                Xp[cols] = X[cols].to_numpy()[perm]            # mêmes lignes mélangées pour tout le groupe
                hausses.append(np.abs(modele.predict(Xp) - y).mean() - ref)
            lignes.append({"horizon": h, "modele": art.noms[h], "groupe": nom, "hausse_mae": np.mean(hausses),
                           "ecart_type": np.std(hausses), "mae_depart": ref})
        if art.noms[h] == "Ridge complet":
            c = modele.named_steps["modele"].coef_
            for var, w in zip(v.X_COLS, c):
                coefs.append({"horizon": h, "variable": var, "coef_standardise": w})
    return pd.DataFrame(lignes), pd.DataFrame(coefs)


def _modif(r, **kw):
    """Copie d'une ligne (Series) avec quelques colonnes remplacées."""
    r = r.copy()
    for k, f in kw.items():
        r[k] = f(r[k])
    return r


PERTURBATIONS = {
    "Dernier T2M_MAX +2 °C": lambda r: _modif(r, T2M_MAX=lambda x: x + 2),
    "Dernier T2M_MAX −2 °C": lambda r: _modif(r, T2M_MAX=lambda x: x - 2),
    "Dernier T2M_MAX ×1,1 (+10 %)": lambda r: _modif(r, T2M_MAX=lambda x: x * 1.1),
    "Dernier T2M_MAX ×0,9 (−10 %)": lambda r: _modif(r, T2M_MAX=lambda x: x * 0.9),
    "Dernière humidité +20 points": lambda r: _modif(r, RH2M=lambda x: min(x + 20, 100.0)),
    "Dernière humidité −20 points": lambda r: _modif(r, RH2M=lambda x: max(x - 20, 0.0)),
}


def robustesse(art, df, pas=5):
    """Effet d'une erreur de saisie sur le DERNIER jour, sur des dates de validation (une date tous les 5 jours)."""
    dates = df.loc["2016-01-10":"2020-12-20"].index[::pas]
    base = {t: pv.prevoir(df.loc[:t], art) for t in dates}
    lignes = []
    for nom, f in PERTURBATIONS.items():
        ecarts = {h: [] for h in v.HORIZONS}; flips = {h: 0 for h in v.HORIZONS}; refus = 0
        for t in dates:
            hist = df.loc[:t].tail(v.FENETRE_MIN).copy()
            hist.iloc[-1] = f(hist.iloc[-1])
            try:
                prev = pv.prevoir(hist, art)
            except ValueError:
                refus += 1
                continue
            for a, b in zip(base[t], prev):
                ecarts[a["horizon"]].append(b["tmax_prevue_c"] - a["tmax_prevue_c"])
                flips[a["horizon"]] += int(a["alerte_pic"] != b["alerte_pic"])
        for h in v.HORIZONS:
            e_ = np.array(ecarts[h])
            lignes.append({"perturbation": nom, "horizon": h, "n_dates": len(e_), "refusees": refus,
                           "decalage_moyen_c": e_.mean(), "decalage_abs_moyen_c": np.abs(e_).mean(),
                           "alertes_modifiees_pct": 100 * flips[h] / max(len(e_), 1)})
    # Entrées absurdes : doivent être REFUSÉES (et non prédites)
    absurdes = {"Fahrenheit au lieu de Celsius (T2M_MAX × 1,8 + 32)": lambda r: _modif(r, T2M_MAX=lambda x: x * 1.8 + 32),
                "Humidité saisie en fraction (0-1) au lieu de % (les 8 jours)": "FRACTION",
                "Valeur manquante dans T2M_MAX": lambda r: _modif(r, T2M_MAX=lambda x: np.nan)}
    refus_tab = []
    for nom, f in absurdes.items():
        n_ref = 0
        for t in dates:
            hist = df.loc[:t].tail(v.FENETRE_MIN).copy()
            if f == "FRACTION":
                hist["RH2M"] = hist["RH2M"] / 100
            else:
                hist.iloc[-1] = f(hist.iloc[-1])
            try:
                pv.prevoir(hist, art)
            except ValueError:
                n_ref += 1
        refus_tab.append({"entree_absurde": nom, "n_dates": len(dates), "refusees": n_ref})
    return pd.DataFrame(lignes), pd.DataFrame(refus_tab)


def cout(df, clim, base, repetitions=5):
    """Durée d'entraînement, énergie estimée, taille du fichier et durée de prédiction (horizon J+3)."""
    h = 3
    train, val = e.donnees_horizon(df, clim, base, h)
    journal = pd.read_csv(e.JOURNAL)
    lignes = []
    for nom, (cols, modele) in e.pipelines().items():
        if nom == "Ridge 3 décalages":
            continue
        pipe = e.construire_pipe(cols, modele)
        n = 50 if nom == "Ridge complet" else repetitions
        debut = time.perf_counter()
        for _ in range(n):
            pipe.fit(train[cols], train["cible"])
        duree = (time.perf_counter() - debut) / n
        un = val[cols].iloc[[0]]
        debut = time.perf_counter()
        for _ in range(200):
            pipe.predict(un)
        pred_ms = 1000 * (time.perf_counter() - debut) / 200
        tmp = SORTIE / "_tmp.joblib"; joblib.dump(pipe, tmp); taille = tmp.stat().st_size / 1024; tmp.unlink()
        mae_val = journal[(journal["horizon"] == f"J+{h}") & (journal["modele"] == nom)]["mae_validation"].iloc[0]
        lignes.append({"modele": nom, "entrainement_s": duree, "energie_mWh": 1000 * PUISSANCE_W * duree / 3600,
                       "taille_ko": taille, "prediction_ms": pred_ms, "mae_validation_J3": mae_val})
    out = pd.DataFrame(lignes)
    out["fois_plus_d_energie_que_ridge"] = out["energie_mWh"] / out.loc[out["modele"] == "Ridge complet", "energie_mWh"].iloc[0]
    return out


def figures(eq, imp, rob):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
    # 1. Équité par saison, horizons 1, 3 et 7
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, h in zip(axes, [1, 3, 7]):
        g = eq[(eq["horizon"] == h) & (eq["critere"] == "saison")].set_index("groupe").loc[ORDRE_SAISONS]
        coul = [ROUGE if m == g["mae"].max() else BLEU for m in g["mae"]]
        ax.bar(range(4), g["mae"], color=coul, yerr=[g["mae"] - g["ic_bas"], g["ic_haut"] - g["mae"]], capsize=3)
        for i, n in enumerate(g["n_jours"]):
            ax.text(i, 0.06, f"{n} j", ha="center", color="white", fontsize=8)
        ax.set_xticks(range(4)); ax.set_xticklabels(["Harmattan\n(déc-fév)", "Chaude\n(mar-mai)", "Pluies\n(juin-sept)", "Après-pluies\n(oct-nov)"], fontsize=8)
        ax.set_title(f"J+{h}")
    axes[0].set_ylabel("MAE sur le test (°C)")
    plt.tight_layout(); plt.savefig(FIG / "fig_j9_equite_saison.png", dpi=150); plt.close()
    # 2. Importance groupée
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    for ax, h in zip(axes, [1, 3]):
        g = imp[imp["horizon"] == h].sort_values("hausse_mae")
        ax.barh(range(len(g)), g["hausse_mae"], xerr=g["ecart_type"], color=[VERT if s.startswith("Saison") else BLEU for s in g["groupe"]], capsize=2)
        ax.set_yticks(range(len(g))); ax.set_yticklabels([s.split(" (")[0] for s in g["groupe"]], fontsize=8)
        ax.set_title(f"J+{h} ({g['modele'].iloc[0]}, MAE de départ {g['mae_depart'].iloc[0]:.2f} °C)", fontsize=9)
        ax.set_xlabel("Hausse de la MAE quand on mélange le groupe (°C)")
    plt.tight_layout(); plt.savefig(FIG / "fig_j9_importance.png", dpi=150); plt.close()
    # 3. Robustesse
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for nom, c, ls in zip(PERTURBATIONS, [ROUGE, "#E67E22", BLEU, VERT, GRIS, "#8E44AD"], ["-", "--", "-", "--", "-", "--"]):
        g = rob[rob["perturbation"] == nom]
        ax.plot(g["horizon"], g["decalage_abs_moyen_c"], marker="o", ms=4, color=c, ls=ls, label=nom)
    ax.set_xlabel("Horizon (jours)"); ax.set_ylabel("Décalage moyen en valeur absolue (°C)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    plt.tight_layout(); plt.savefig(FIG / "fig_j9_robustesse.png", dpi=150); plt.close()


def main():
    SORTIE.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    df = v.charger(e.DONNEES)
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])
    base = v.construire_variables(df, clim)
    art = pv.charger_artefacts()
    eq = equite(); eq.round(3).to_csv(SORTIE / "equite_par_groupe.csv", index=False)
    imp, coefs = explicabilite(art, df, clim, base)
    imp.round(3).to_csv(SORTIE / "importance_groupee.csv", index=False); coefs.round(3).to_csv(SORTIE / "coefficients_ridge.csv", index=False)
    rob, refus = robustesse(art, df)
    rob.round(3).to_csv(SORTIE / "robustesse.csv", index=False); refus.to_csv(SORTIE / "entrees_absurdes.csv", index=False)
    co = cout(df, clim, base); co.round(4).to_csv(SORTIE / "cout.csv", index=False)
    figures(eq, imp, rob)
    return eq, imp, coefs, rob, refus, co


if __name__ == "__main__":
    t = time.time(); main(); print(f"Audit terminé en {time.time() - t:.0f} s -> {SORTIE}")
