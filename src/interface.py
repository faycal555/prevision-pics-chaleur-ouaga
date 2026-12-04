"""Interface Streamlit (jalon J7). Lancer : streamlit run src/interface.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevision as pv
import variables as v

st.set_page_config(page_title="Pics de chaleur à Ouagadougou", page_icon="🌡️")
st.title("Prévision des pics de chaleur à Ouagadougou")
st.caption("Outil pédagogique, pas un bulletin météo officiel. Données : réanalyse NASA POWER, un seul point.")


@st.cache_resource
def charger():
    return pv.charger_artefacts()


@st.cache_data
def exemple():
    df = v.charger(pv.RACINE / "data" / "processed" / "nasa_power_propre.csv")
    return df.tail(v.FENETRE_MIN).reset_index()


art = charger()
st.write("Saisissez **8 jours consécutifs** d'observations (le dernier jour est « aujourd'hui »). "
         "Le tableau est prérempli avec les 8 derniers jours de nos données ; modifiez-le librement.")
tableau = st.data_editor(exemple(), num_rows="fixed", hide_index=True, key="obs")
if st.button("Prévoir J+1 à J+7"):
    hist = tableau.copy(); hist["date"] = pd.to_datetime(hist["date"]); hist = hist.set_index("date")
    try:
        prev = pd.DataFrame(pv.prevoir(hist, art))
    except ValueError as err:
        st.error(f"Entrée refusée : {err}")
    else:
        if not prev["plausible"].all():
            st.warning("Une prévision est invraisemblable : ne pas l'utiliser.")
        prev["Jour de pic ?"] = prev["alerte_pic"].map({True: "OUI ⚠️", False: "non"})
        st.dataframe(prev[["horizon", "date_cible", "tmax_prevue_c", "seuil_alerte_c", "Jour de pic ?", "erreur_moyenne_attendue_c"]]
                     .rename(columns={"horizon": "J+", "date_cible": "Date visée", "tmax_prevue_c": "T max prévue (°C)",
                                      "seuil_alerte_c": "Seuil d'alerte (°C)", "erreur_moyenne_attendue_c": "Erreur moyenne attendue (°C)"}),
                     hide_index=True)
        st.line_chart(prev.set_index("date_cible")[["tmax_prevue_c", "seuil_alerte_c"]])
        st.caption("L'erreur attendue vient du test 2021-2025. Au-delà de J+3, le gain sur la climatologie est faible.")
