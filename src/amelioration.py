"""Jalon J6 : modèle amélioré et comparé, sur la VALIDATION seulement.

Le jeu de test n'est pas utilisé ici (il a déjà servi une fois au J5). Toute décision se prend sur la validation.
Protocole : entraînement (cibles <= 2015), validation (cibles 2016-2020), TimeSeriesSplit à 4 plis dans l'entraînement.
Le seuil d'alerte est choisi sur les prévisions hors-échantillon de l'ENTRAÎNEMENT (jamais sur la validation),
puis appliqué tel quel à la validation : le F1 de validation n'est donc pas optimiste.

Écrit : reports/comparaison_j6.csv, et ajoute les lignes du J6 au journal reports/journal_experiences.csv.
Usage : python src/amelioration.py
"""
import pickle
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error as mae, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src import variables as v                      # noqa: E402
from src import modeles as m                        # noqa: E402
from src.evaluation import indices_blocs, f1_vectorise, ic as intervalle   # noqa: E402
from src.entrainement import commit                 # noqa: E402  (hash Git du code utilisé)

warnings.filterwarnings("ignore")
DONNEES = RACINE / "data" / "processed" / "nasa_power_propre.csv"
SORTIE = RACINE / "reports" / "comparaison_j6.csv"
JOURNAL = RACINE / "reports" / "journal_experiences.csv"
SEUILS_TEMP = np.round(np.arange(36.0, 42.01, 0.1), 1)
SEUILS_PROBA = np.round(np.arange(0.05, 0.96, 0.01), 2)
AUTEUR = "H. Balima"

# Candidats de régression : nom affiché, pipeline, variables, famille
J5 = {"J5 Ridge (14 var.)": ("ridge", v.X_COLS), "J5 Boosting (14 var.)": ("boosting", v.X_COLS)}
V2 = {"J6 Ridge (23 var.)": ("ridge", v.X_COLS_V2),
      "J6 Boosting (23 var.)": ("boosting", v.X_COLS_V2),
      "J6 Boosting sur anomalie (23 var.)": ("boosting_anomalie", v.X_COLS_V2)}
# Le Ridge sur anomalie est exclu : un modèle linéaire contient déjà la climatologie comme variable, il donne exactement le même résultat que le Ridge.
CLASSIF = {"J6 Classif. logistique pondérée": "classif_logistique", "J6 Classif. boosting pondéré": "classif_boosting"}


def meilleur_seuil(vrai, score, grille):
    f1s = [f1_score(vrai, score > s, zero_division=0) for s in grille]
    return float(grille[int(np.argmax(f1s))])


def temps_prediction_ms(modele, ligne, n=30):
    t0 = time.perf_counter()
    for _ in range(n):
        modele.predict(ligne)
    return (time.perf_counter() - t0) / n * 1000


def charger_donnees():
    df = v.charger(DONNEES)
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])
    p95 = df.loc[:"2015", "T2M_MAX"].quantile(0.95)
    return df, clim, p95, v.construire_variables_v2(df, clim)


def evaluer_horizon(h, df, clim, p95, base):
    d = v.ajouter_cible(base, df, clim, h)
    train, val = v.decouper(d)
    y_tr, y_va = train["cible"].values, val["cible"].values
    vrai_tr, vrai_va = y_tr > p95, y_va > p95
    idx = indices_blocs(len(val))
    cv = TimeSeriesSplit(n_splits=4)
    lignes, predictions = [], {}

    def ligne_base(nom, **kw):
        return {"horizon": h, "modele": nom, **kw}

    # --- Références ---
    refs = {"Référence : persistance": val["tmax_t0"].values, "Référence : climatologie": val["clim_cible"].values}
    boot_ref = {}
    for nom, pred in refs.items():
        alerte = pred > p95
        boot_ref[nom] = np.abs(pred - y_va)[idx].mean(1)
        lignes.append(ligne_base(nom, famille="référence", n_variables=0, mae_val=mae(y_va, pred),
                                 ic_mae=intervalle(boot_ref[nom]), biais_pic=(pred - y_va)[vrai_va].mean(),
                                 biais_hors_pic=(pred - y_va)[~vrai_va].mean(), seuil=p95,
                                 f1=f1_score(vrai_va, alerte, zero_division=0), precision=precision_score(vrai_va, alerte, zero_division=0),
                                 rappel=recall_score(vrai_va, alerte, zero_division=0), ap=average_precision_score(vrai_va, pred),
                                 ic_f1=intervalle(f1_vectorise(vrai_va, alerte, idx))))
        predictions[nom] = pred
    ref_nom = min(refs, key=lambda k: mae(y_va, refs[k]))

    # --- Régressions ---
    boots = {}
    for nom, (cle, cols) in {**J5, **V2}.items():
        oof = np.full(len(train), np.nan); maes_cv = []
        for tr, te in cv.split(train):
            mod = m.construire(cle, cols).fit(train.iloc[tr][cols], y_tr[tr])
            oof[te] = mod.predict(train.iloc[te][cols]); maes_cv.append(mae(y_tr[te], oof[te]))
        t0 = time.perf_counter(); final = m.construire(cle, cols).fit(train[cols], y_tr); t_fit = time.perf_counter() - t0
        pred = final.predict(val[cols])
        seuil = meilleur_seuil(vrai_tr[~np.isnan(oof)], oof[~np.isnan(oof)], SEUILS_TEMP)   # choisi sans toucher la validation
        alerte = pred > seuil
        boots[nom] = np.abs(pred - y_va)[idx].mean(1)
        predictions[nom] = pred
        lignes.append(ligne_base(nom, famille="régression", n_variables=len(cols), mae_cv=np.mean(maes_cv), sd_cv=np.std(maes_cv),
                                 mae_val=mae(y_va, pred), ic_mae=intervalle(boots[nom]),
                                 rmse_val=float(np.sqrt(np.mean((pred - y_va) ** 2))),
                                 biais_pic=(pred - y_va)[vrai_va].mean(), biais_hors_pic=(pred - y_va)[~vrai_va].mean(),
                                 seuil=seuil, f1=f1_score(vrai_va, alerte, zero_division=0),
                                 precision=precision_score(vrai_va, alerte, zero_division=0), rappel=recall_score(vrai_va, alerte, zero_division=0),
                                 ap=average_precision_score(vrai_va, pred), ic_f1=intervalle(f1_vectorise(vrai_va, alerte, idx)),
                                 temps_entrainement_s=t_fit, taille_ko=len(pickle.dumps(final)) / 1024,
                                 temps_prediction_ms=temps_prediction_ms(final, val[cols].iloc[[0]])))

    # --- Réseau de neurones : en comparaison seulement (le cours : rarement utile sur un tableau) ---
    t0 = time.perf_counter(); mlp = m.construire("mlp", v.X_COLS_V2).fit(train[v.X_COLS_V2], y_tr); t_fit = time.perf_counter() - t0
    pred = mlp.predict(val[v.X_COLS_V2]); boots["J6 Réseau de neurones (23 var.)"] = np.abs(pred - y_va)[idx].mean(1)
    lignes.append(ligne_base("J6 Réseau de neurones (23 var.)", famille="réseau de neurones", n_variables=len(v.X_COLS_V2),
                             mae_val=mae(y_va, pred), ic_mae=intervalle(boots["J6 Réseau de neurones (23 var.)"]),
                             biais_pic=(pred - y_va)[vrai_va].mean(), biais_hors_pic=(pred - y_va)[~vrai_va].mean(),
                             ap=average_precision_score(vrai_va, pred), temps_entrainement_s=t_fit,
                             taille_ko=len(pickle.dumps(mlp)) / 1024, temps_prediction_ms=temps_prediction_ms(mlp, val[v.X_COLS_V2].iloc[[0]])))

    # --- Classification directe du pic (cible mieux choisie pour l'alerte) ---
    boots_f1 = {}
    for nom, cle in CLASSIF.items():
        oof = np.full(len(train), np.nan)
        for tr, te in cv.split(train):
            mod = m.construire(cle, v.X_COLS_V2).fit(train.iloc[tr][v.X_COLS_V2], vrai_tr[tr])
            oof[te] = mod.predict_proba(train.iloc[te][v.X_COLS_V2])[:, 1]
        t0 = time.perf_counter(); final = m.construire(cle, v.X_COLS_V2).fit(train[v.X_COLS_V2], vrai_tr); t_fit = time.perf_counter() - t0
        proba = final.predict_proba(val[v.X_COLS_V2])[:, 1]
        seuil = meilleur_seuil(vrai_tr[~np.isnan(oof)], oof[~np.isnan(oof)], SEUILS_PROBA)
        alerte = proba > seuil
        boots_f1[nom] = f1_vectorise(vrai_va, alerte, idx)
        lignes.append(ligne_base(nom, famille="classification du pic", n_variables=len(v.X_COLS_V2), seuil=seuil,
                                 f1=f1_score(vrai_va, alerte, zero_division=0), precision=precision_score(vrai_va, alerte, zero_division=0),
                                 rappel=recall_score(vrai_va, alerte, zero_division=0), ap=average_precision_score(vrai_va, proba),
                                 ic_f1=intervalle(boots_f1[nom]), temps_entrainement_s=t_fit, taille_ko=len(pickle.dumps(final)) / 1024,
                                 temps_prediction_ms=temps_prediction_ms(final, val[v.X_COLS_V2].iloc[[0]])))

    # --- Gains appariés (mêmes blocs de jours pour tous les modèles) ---
    j5_retenu = "J5 Boosting (14 var.)" if h <= 2 else "J5 Ridge (14 var.)"     # modèles retenus au J5
    res = pd.DataFrame(lignes)
    for col in ["gain_vs_ref_pct", "ic_gain_vs_ref_bas", "ic_gain_vs_ref_haut", "gain_vs_j5_pct", "ic_gain_vs_j5_bas", "ic_gain_vs_j5_haut"]:
        res[col] = np.nan
    mae_ref = mae(y_va, refs[ref_nom])
    mae_j5 = res.loc[res.modele == j5_retenu, "mae_val"].iloc[0]
    for i, r in res.iterrows():
        nom = r["modele"]
        if nom in boots or nom in boot_ref:
            b = boots.get(nom, boot_ref.get(nom))
            g_ref = intervalle(100 * (1 - b / boot_ref[ref_nom]))
            g_j5 = intervalle(100 * (1 - b / boots[j5_retenu]))
            res.loc[i, ["gain_vs_ref_pct", "ic_gain_vs_ref_bas", "ic_gain_vs_ref_haut"]] = [100 * (1 - r["mae_val"] / mae_ref), g_ref[0], g_ref[1]]
            res.loc[i, ["gain_vs_j5_pct", "ic_gain_vs_j5_bas", "ic_gain_vs_j5_haut"]] = [100 * (1 - r["mae_val"] / mae_j5), g_j5[0], g_j5[1]]
    res["j5_retenu"] = j5_retenu
    res["meilleure_ref"] = ref_nom
    res["n_pics_val"] = int(vrai_va.sum())
    return res, predictions, val


def choisir_regression(res_h):
    """Même règle qu'au J5, fixée avant : meilleur MAE de validation ; si d'autres modèles sont à moins d'un écart-type
    de validation croisée, on prend le plus simple (ordre : Ridge, Ridge anomalie, Boosting, Boosting anomalie)."""
    ordre = ["J6 Ridge (23 var.)", "J6 Boosting (23 var.)", "J6 Boosting sur anomalie (23 var.)"]
    sub = res_h[res_h["modele"].isin(ordre)].copy()
    best = sub.loc[sub["mae_val"].idxmin()]
    proches = sub[sub["mae_val"] <= best["mae_val"] + best["sd_cv"]].copy()
    proches["rang"] = proches["modele"].map(ordre.index)
    return proches.sort_values("rang").iloc[0]["modele"]


def run():
    df, clim, p95, base = charger_donnees()
    morceaux = []
    for h in v.HORIZONS:
        res, _, _ = evaluer_horizon(h, df, clim, p95, base)
        morceaux.append(res)
        print(f"J+{h} fait", flush=True)
    tout = pd.concat(morceaux, ignore_index=True)
    for c in ["ic_mae", "ic_f1"]:
        tout[c + "_bas"] = tout[c].map(lambda x: x[0] if isinstance(x, (list, tuple, np.ndarray)) else np.nan)
        tout[c + "_haut"] = tout[c].map(lambda x: x[1] if isinstance(x, (list, tuple, np.ndarray)) else np.nan)
        tout = tout.drop(columns=c)
    tout.to_csv(SORTIE, index=False)
    ecrire_journal(tout)
    return tout


def ecrire_journal(tout):
    """Ajoute les expériences du J6 au journal (sans toucher aux lignes du J4)."""
    existant = pd.read_csv(JOURNAL)
    existant = existant[~existant["commentaire"].fillna("").str.startswith("J6")]
    lignes = []
    for _, r in tout.iterrows():
        if r["famille"] == "référence":
            continue
        lignes.append({"date": date.today().isoformat(), "auteur": AUTEUR, "commit": commit(), "horizon": f"J+{int(r['horizon'])}",
                       "modele": r["modele"], "variables": f"{int(r['n_variables'])} variables" if r["n_variables"] else "",
                       "protocole": "TimeSeriesSplit 4 plis ; validation 2016-2020 ; seuil d'alerte choisi hors-échantillon sur l'entraînement",
                       "mae_cv": r.get("mae_cv"), "ecart_type_cv": r.get("sd_cv"), "mae_validation": r.get("mae_val"),
                       "f1_pic_validation": r.get("f1"), "precision_validation": r.get("precision"), "rappel_validation": r.get("rappel"),
                       "graine": m.GRAINE, "commentaire": f"J6 : {r['famille']}"})
    nouveau = pd.concat([existant, pd.DataFrame(lignes)], ignore_index=True)
    nouveau.round(3).to_csv(JOURNAL, index=False)


if __name__ == "__main__":
    out = run()
    pd.set_option("display.width", 220)
    print(out.pivot(index="modele", columns="horizon", values="mae_val").round(3).to_string())
