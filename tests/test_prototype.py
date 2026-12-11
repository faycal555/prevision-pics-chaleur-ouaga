"""Tests automatiques du prototype (jalon J7) : cohérence, entrées invalides, plausibilité, reproductibilité, API."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
import entrainement as e
import entrainer
import prevision as pv
import surveillance
import variables as v


@pytest.fixture(scope="session")
def donnees():
    df = v.charger(e.DONNEES)
    return df, v.climatologie(df.loc[:"2015", "T2M_MAX"])


@pytest.fixture(scope="session")
def dossier_modeles(tmp_path_factory):
    d = tmp_path_factory.mktemp("modeles")
    entrainer.main(sortie=d)           # entraîne vraiment : le test ne dépend pas d'un fichier déjà présent
    return d


@pytest.fixture()
def client(dossier_modeles, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("PREVISION_MODELES", str(dossier_modeles))
    monkeypatch.setenv("PREVISION_LOGS", str(tmp_path / "logs"))
    import api
    with TestClient(api.app) as c:
        yield c


def charge_utile(df, fin, n=8, horizons=None):
    h = df.loc[:fin].tail(n).reset_index()
    h["date"] = h["date"].dt.strftime("%Y-%m-%d")
    out = {"observations": h.to_dict("records")}
    if horizons:
        out["horizons"] = horizons
    return out


def test_variables_identiques_entrainement_et_service(donnees):
    """Pas de décalage entre entraînement et service : mêmes variables, à la décimale près, pour les 7 horizons."""
    df, clim = donnees
    base = v.construire_variables(df, clim)
    for t in ["2016-03-14", "2018-04-30", "2020-07-02", "2023-02-11", "2025-10-05"]:
        t = pd.Timestamp(t)
        for h in v.HORIZONS:
            ligne = pv.variables_pour_prediction(df.loc[:t], clim, h)         # service : 8 jours seulement
            ref = v.ajouter_cible(base, df, clim, h).loc[[t]]                  # entraînement : tout l'historique
            assert np.allclose(ligne[v.X_COLS].values.astype(float), ref[v.X_COLS].values.astype(float)), (t, h)
            assert pd.Timestamp(ligne["date_cible"].iloc[0]) == pd.Timestamp(ref["date_cible"].iloc[0])


def mauvaises_entrees(df):
    ok = charge_utile(df, "2020-05-01")
    def variante(f):
        x = json.loads(json.dumps(ok)); f(x); return x
    return {
        "humidité 150 %": variante(lambda x: x["observations"][3].update(RH2M=150)),
        "température absurde": variante(lambda x: x["observations"][7].update(T2M_MAX=95)),
        "pluie négative": variante(lambda x: x["observations"][0].update(PRECTOTCORR=-3)),
        "max < min": variante(lambda x: x["observations"][2].update(T2M_MAX=20, T2M_MIN=25)),
        "seulement 7 jours": variante(lambda x: x.update(observations=x["observations"][1:])),
        "jour manquant": variante(lambda x: x["observations"].pop(4)),
        "colonne absente": variante(lambda x: x["observations"][5].pop("WS2M")),
        "horizon 9": variante(lambda x: x.update(horizons=[9])),
        "texte à la place d'un nombre": variante(lambda x: x["observations"][1].update(T2M="chaud")),
    }


def test_entrees_invalides_refusees_avec_422(client, donnees):
    for nom, charge in mauvaises_entrees(donnees[0]).items():
        r = client.post("/prevision", json=charge)
        assert r.status_code == 422, f"« {nom} » aurait dû être refusée (reçu {r.status_code})"
    assert not (Path(__import__("os").environ["PREVISION_LOGS"]) / "requetes.csv").exists(), "une entrée refusée ne doit pas être journalisée"


def test_previsions_plausibles(dossier_modeles, donnees):
    """Sur 80 dates réparties sur 2016-2025, toute prévision est dans la plage plausible et l'erreur reste raisonnable."""
    df, _ = donnees
    art = pv.charger_artefacts(dossier_modeles)
    dates = df.loc["2016-01-10":"2025-12-20"].index[::46]
    erreurs = []
    for t in dates:
        for p in pv.prevoir(df.loc[:t], art):
            assert pv.PLAGE_PREVISION[0] <= p["tmax_prevue_c"] <= pv.PLAGE_PREVISION[1] and p["plausible"]
            vrai = df["T2M_MAX"].get(pd.Timestamp(p["date_cible"]))
            if vrai is not None and not np.isnan(vrai):
                erreurs.append(abs(p["tmax_prevue_c"] - vrai))
    assert len(erreurs) > 400 and np.mean(erreurs) < 2.5     # la MAE du test est de 1,1 à 1,6 : 2,5 serait une panne


def test_reproductibilite_meme_donnees_memes_predictions(dossier_modeles, tmp_path, donnees):
    entrainer.main(sortie=tmp_path)
    a, b = pv.charger_artefacts(dossier_modeles), pv.charger_artefacts(tmp_path)
    df, _ = donnees
    for t in ["2019-04-20", "2022-03-03"]:
        pa, pb = pv.prevoir(df.loc[:t], a), pv.prevoir(df.loc[:t], b)
        assert [x["tmax_prevue_c"] for x in pa] == [x["tmax_prevue_c"] for x in pb]
    assert a.fiche["donnees"]["sha256"] == b.fiche["donnees"]["sha256"]       # même empreinte des données


def test_modele_livre_reproduit_les_predictions_du_j5(dossier_modeles, donnees):
    """Le modèle du prototype est bien celui évalué au J5 : mêmes prévisions que reports/predictions_test.csv."""
    df, _ = donnees
    art = pv.charger_artefacts(dossier_modeles)
    p5 = pd.read_csv(RACINE / "reports" / "predictions_test.csv", parse_dates=["date"])
    for t in ["2021-03-10", "2024-05-02"]:
        mine = {p["horizon"]: p["tmax_prevue_c"] for p in pv.prevoir(df.loc[:t], art)}
        for h in v.HORIZONS:
            attendu = float(p5[(p5.horizon == h) & (p5.date == t)]["pred_modele"].iloc[0])
            assert abs(mine[h] - attendu) < 0.01, (t, h)


def test_api_repond_200_avec_les_bons_champs(client, donnees):
    assert client.get("/sante").json() == {"statut": "ok"}
    r = client.post("/prevision", json=charge_utile(donnees[0], "2023-04-15"))
    assert r.status_code == 200
    corps = r.json()
    assert corps["derniere_observation"] == "2023-04-15" and len(corps["previsions"]) == 7
    for p in corps["previsions"]:
        assert {"horizon", "date_cible", "tmax_prevue_c", "seuil_alerte_c", "alerte_pic", "erreur_moyenne_attendue_c", "modele", "plausible"} <= set(p)
        assert isinstance(p["alerte_pic"], bool)
    assert [p["horizon"] for p in corps["previsions"]] == [1, 2, 3, 4, 5, 6, 7]
    un = client.post("/prevision", json=charge_utile(donnees[0], "2023-04-15", horizons=[3])).json()["previsions"]
    assert len(un) == 1 and un[0]["horizon"] == 3
    assert (Path(__import__("os").environ["PREVISION_LOGS"]) / "requetes.csv").exists()
    assert client.get("/fiche").json()["donnees_personnelles"] == "aucune"


def test_fichier_modele_modifie_est_refuse(dossier_modeles, tmp_path):
    copie = tmp_path / "copie"; shutil.copytree(dossier_modeles, copie)
    with open(copie / "modeles.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="empreinte"):
        pv.charger_artefacts(copie)


def test_surveillance_declenche_l_alerte_quand_l_erreur_double(tmp_path, donnees):
    df, _ = donnees
    fiche = json.loads((RACINE / "models" / "fiche_modele.json").read_text(encoding="utf-8"))
    attendu = fiche["performance_test_avant_reentrainement"]["1"]["mae_test"]
    dates = df.loc["2024-01-01":"2024-03-31"].index
    def logs(decalage):
        return pd.DataFrame({"horodatage": "x", "derniere_date": (dates - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), "horizon": 1,
                             "date_cible": dates.strftime("%Y-%m-%d"), "tmax_prevue_c": df.loc[dates, "T2M_MAX"].values + decalage, "alerte_pic": False})
    bon, mauvais = tmp_path / "bon.csv", tmp_path / "mauvais.csv"
    logs(attendu).to_csv(bon, index=False); logs(2.5 * attendu).to_csv(mauvais, index=False)
    assert surveillance.evaluer(bon, df, fiche).iloc[0]["statut"] == "ok"
    assert surveillance.evaluer(mauvais, df, fiche).iloc[0]["statut"].startswith("ALERTE")


def test_interface_streamlit_s_execute_sans_erreur():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(RACINE / "src" / "interface.py"), default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception and len(at.dataframe) == 2     # le tableau de saisie + le tableau des prévisions


def test_interface_date_choisie_remplit_le_tableau_avec_la_base(donnees):
    import datetime
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(RACINE / "src" / "interface.py"), default_timeout=60).run()
    at.date_input(key="depart").set_value(datetime.date(2019, 4, 1)).run()
    assert not at.exception
    saisie = at.dataframe[0].value if at.dataframe else None
    if saisie is None:      # selon la version de Streamlit, le data_editor est exposé à part
        saisie = at.get("arrow_data_frame")[0].value
    attendu = donnees[0].loc["2019-03-25":"2019-04-01"]
    assert list(saisie["date"]) == [d.strftime("%Y-%m-%d") for d in attendu.index]
    assert saisie["T2M_MAX"].round(2).tolist() == attendu["T2M_MAX"].round(2).tolist()


def test_interface_compare_la_prevision_a_l_observe():
    import datetime
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(RACINE / "src" / "interface.py"), default_timeout=60).run()
    at.date_input(key="depart").set_value(datetime.date(2019, 4, 1)).run()
    at.button[0].click().run()
    assert not at.exception
    detail = at.dataframe[-1].value
    assert "T max observée (°C)" in detail.columns and detail["T max observée (°C)"].notna().all()
    assert {m.label for m in at.metric} >= {"Erreur moyenne", "Pics réels", "Pics manqués", "Fausses alertes"}


def test_interface_sans_observe_apres_la_fin_des_donnees():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(RACINE / "src" / "interface.py"), default_timeout=60).run()
    at.button[0].click().run()          # date par défaut : 31/12/2025, jours visés hors de la base
    assert not at.exception and len(at.metric) == 0
    assert "T max observée (°C)" not in at.dataframe[-1].value.columns
