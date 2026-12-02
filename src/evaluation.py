"""Évaluation rigoureuse (jalon J5).

Deux commandes :
  python src/evaluation.py choix   # modèle et seuil retenus sur la VALIDATION seule (test non touché)
  python src/evaluation.py test    # évaluation sur le TEST, UNE SEULE FOIS (refuse de se relancer)

Le notebook 03_evaluation.ipynb lit ensuite reports/predictions_test.csv : il ne réentraîne rien sur le test.
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error as mae,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import variables as v
import entrainement as e

RACINE = Path(__file__).resolve().parents[1]
JOURNAL_J4 = RACINE / "reports" / "journal_experiences.csv"
CHOIX = RACINE / "reports" / "choix_modele_seuil.csv"
PRED_TEST = RACINE / "reports" / "predictions_test.csv"
MARQUEUR = RACINE / "reports" / "test_utilise.txt"
JOURNAL_TEST = RACINE / "reports" / "journal_test.csv"
DEBUT_TEST, FIN_TEST = pd.Timestamp("2021-01-01"), pd.Timestamp("2025-12-31")
# Du plus simple au plus complexe : sert à départager des modèles indiscernables
ORDRE = ["Ridge 3 décalages", "Ridge complet", "Gradient boosting", "Forêt aléatoire", "Gradient boosting réglé"]
SEUILS = np.round(np.arange(36.0, 42.01, 0.1), 1)


def preparer():
    df = v.charger(e.DONNEES)
    clim = v.climatologie(df.loc[:"2015", "T2M_MAX"])        # entraînement seul
    seuil_pic = df.loc[:"2015", "T2M_MAX"].quantile(0.95)    # entraînement seul
    return df, clim, seuil_pic, v.construire_variables(df, clim)


def construire_modele(nom, train, h):
    """Entraîne le pipeline retenu sur l'ENTRAÎNEMENT seul (cibles <= 2015)."""
    y = train["cible"]
    if nom == "Gradient boosting réglé":
        grille = {"modele__max_depth": [3, None], "modele__learning_rate": [0.05, 0.1], "modele__max_iter": [100, 300]}
        pipe = e.construire_pipe(v.X_COLS, HistGradientBoostingRegressor(random_state=e.GRAINE))
        rech = GridSearchCV(pipe, grille, cv=TimeSeriesSplit(n_splits=4), scoring="neg_mean_absolute_error")
        rech.fit(train[v.X_COLS], y)
        return rech.best_estimator_, v.X_COLS
    cols, modele = e.pipelines()[nom]
    return e.construire_pipe(cols, modele).fit(train[cols], y), cols


def choisir_modele(journal, h):
    """Règle fixée à l'avance : meilleur MAE de validation ; si d'autres modèles sont à moins d'un
    écart-type de validation croisée du meilleur, on prend le plus simple."""
    sub = journal[(journal["horizon"] == f"J+{h}") & journal["modele"].isin(ORDRE)].copy()
    meilleur = sub.loc[sub["mae_validation"].idxmin()]
    tol = meilleur["ecart_type_cv"]
    proches = sub[sub["mae_validation"] <= meilleur["mae_validation"] + tol].copy()
    proches["rang"] = proches["modele"].map(ORDRE.index)
    retenu = proches.sort_values("rang").iloc[0]
    return retenu["modele"], meilleur["modele"], float(tol), float(retenu["mae_validation"] - meilleur["mae_validation"])


def metriques_pic_binaires(vrai, pred):
    return {"precision": precision_score(vrai, pred, zero_division=0), "rappel": recall_score(vrai, pred, zero_division=0),
            "f1": f1_score(vrai, pred, zero_division=0)}


def phase_choix():
    df, clim, seuil_pic, base = preparer()
    journal = pd.read_csv(JOURNAL_J4)
    lignes = []
    for h in v.HORIZONS:
        train, val = e.donnees_horizon(df, clim, base, h)
        nom, meilleur, tol, ecart = choisir_modele(journal, h)
        pipe, cols = construire_modele(nom, train, h)
        pred = pipe.predict(val[cols])
        vrai = (val["cible"] > seuil_pic).astype(int)
        # Seuil d'alerte réglé sur la VALIDATION : on maximise le F1 « pic » (critère de la fiche de cadrage)
        f1s = [f1_score(vrai, (pred > s).astype(int), zero_division=0) for s in SEUILS]
        s_opt = float(SEUILS[int(np.argmax(f1s))])
        m_opt = metriques_pic_binaires(vrai, (pred > s_opt).astype(int))
        m_def = metriques_pic_binaires(vrai, (pred > seuil_pic).astype(int))
        m_per = metriques_pic_binaires(vrai, (val["tmax_t0"] > seuil_pic).astype(int))
        lignes.append({"horizon": h, "modele_retenu": nom, "meilleur_mae_validation": meilleur,
                       "tolerance_ecart_type_cv": round(tol, 3), "perte_mae_vs_meilleur": round(ecart, 3),
                       "mae_validation": round(mae(val["cible"], pred), 3),
                       "seuil_alerte_c": s_opt, "f1_val_seuil_choisi": round(m_opt["f1"], 3),
                       "precision_val": round(m_opt["precision"], 3), "rappel_val": round(m_opt["rappel"], 3),
                       "f1_val_seuil_p95": round(m_def["f1"], 3), "f1_val_persistance": round(m_per["f1"], 3)})
    res = pd.DataFrame(lignes)
    res.to_csv(CHOIX, index=False)
    print(res.to_string(index=False))
    print("\nÉcrit :", CHOIX.name, "(le test n'a PAS été utilisé)")


def phase_test():
    if PRED_TEST.exists():
        print(f"REFUS : le test a déjà été utilisé ({MARQUEUR.read_text(encoding='utf-8').strip() if MARQUEUR.exists() else PRED_TEST.name}).\n"
              "Le jeu de test ne sert qu'une seule fois. Les résultats sont dans reports/predictions_test.csv.")
        sys.exit(1)
    df, clim, seuil_pic, base = preparer()
    choix = pd.read_csv(CHOIX).set_index("horizon")
    lignes = []
    for h in v.HORIZONS:
        d = v.ajouter_cible(base, df, clim, h)
        train = d[d["date_cible"] <= v.FIN_ENTRAINEMENT]
        test = d[(d["date_cible"] >= DEBUT_TEST) & (d["date_cible"] <= FIN_TEST)]
        nom = choix.loc[h, "modele_retenu"]
        pipe, cols = construire_modele(nom, train, h)
        out = pd.DataFrame({"horizon": h, "date": test.index, "date_cible": test["date_cible"].values,
                            "y_vrai": test["cible"].values, "pred_modele": pipe.predict(test[cols]),
                            "pred_persistance": test["tmax_t0"].values, "pred_climatologie": test["clim_cible"].values,
                            "modele": nom})
        lignes.append(out)
    pd.concat(lignes).to_csv(PRED_TEST, index=False)
    MARQUEUR.write_text(f"Jeu de test 2021-2025 utilisé une seule fois le {date.today().isoformat()} par src/evaluation.py test\n",
                        encoding="utf-8")
    print("Test utilisé une seule fois. Écrit :", PRED_TEST.name)


# ---------- Fonctions de mesure (utilisées par le notebook, sur predictions_test.csv) ----------

def bilan(y, p):
    err = np.asarray(p) - np.asarray(y)
    return {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)), "Biais": np.mean(err),
            "R²": r2_score(y, p)}


def indices_blocs(n, longueur=30, n_tirages=2000, graine=42):
    """Bootstrap par blocs de jours consécutifs (les jours voisins se ressemblent : autocorrélation ~0,9)."""
    rng = np.random.default_rng(graine)
    n_blocs = int(np.ceil(n / longueur))
    debuts = rng.integers(0, n - longueur + 1, size=(n_tirages, n_blocs))
    idx = (debuts[:, :, None] + np.arange(longueur)).reshape(n_tirages, -1)[:, :n]
    return idx


def f1_vectorise(vrai, pred, idx):
    v_, p_ = vrai[idx], pred[idx]
    tp = (v_ & p_).sum(axis=1); fp = (~v_ & p_).sum(axis=1); fn = (v_ & ~p_).sum(axis=1)
    return np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def ic(x):
    return np.percentile(x, [2.5, 97.5])


if __name__ == "__main__":
    commande = sys.argv[1] if len(sys.argv) > 1 else ""
    if commande == "choix":
        phase_choix()
    elif commande == "test":
        phase_test()
    else:
        print(__doc__)
