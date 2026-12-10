"""Interface Streamlit (jalon J7, version « Harmattan »). Lancer : streamlit run src/interface.py"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevision as pv
import variables as v

st.set_page_config(page_title="Harmattan — pics de chaleur à Ouagadougou", page_icon="🔥", layout="wide")

CSS = """
<style>
.block-container{padding-top:4rem;max-width:1250px}
#MainMenu, footer{visibility:hidden}
.hero{background:radial-gradient(120% 140% at 0% 0%,#FF8A3D 0%,#D9441F 38%,#2A1530 100%);
      border-radius:22px;padding:34px 40px;margin-bottom:26px;box-shadow:0 18px 50px rgba(217,68,31,.25)}
.hero small{letter-spacing:.2em;text-transform:uppercase;font-weight:600;color:#FFE3C9;font-size:.78rem}
.hero h1{margin:6px 0 8px;font-size:2.5rem;line-height:1.1;color:#fff;font-weight:800}
.hero p{margin:0;color:#FFE9D6;font-size:1.02rem;max-width:760px}
.chips{margin-top:16px}
.chip{display:inline-block;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.28);
      color:#fff;border-radius:999px;padding:4px 14px;margin-right:8px;font-size:.82rem}
.grid{display:grid;grid-template-columns:repeat(7,1fr);gap:12px;margin:8px 0 22px}
.day{background:#182033;border:1px solid #27324B;border-radius:16px;padding:16px 12px;text-align:center}
.day.hot{background:linear-gradient(160deg,#5A1D12,#2B1020);border-color:#FF8A3D;box-shadow:0 0 0 1px #FF8A3D55,0 10px 30px rgba(255,138,61,.25)}
.day .j{font-weight:800;color:#FF8A3D;font-size:.95rem;letter-spacing:.06em}
.day .d{color:#9AA6BF;font-size:.78rem;margin-bottom:8px}
.day .t{font-size:2.1rem;font-weight:800;line-height:1.05;color:#F2EEE6}
.day .u{font-size:.9rem;color:#9AA6BF}
.day .b{margin-top:10px;font-size:.78rem;font-weight:700;border-radius:999px;padding:3px 0}
.b.ok{background:#1E2A44;color:#8FA3C8}
.b.hot{background:#FF8A3D;color:#2A1008}
.day .e{margin-top:8px;font-size:.74rem;color:#7F8CA8}
.step{color:#FF8A3D;font-weight:700;letter-spacing:.14em;text-transform:uppercase;font-size:.78rem;margin:6px 0 2px}
.note{color:#8FA3C8;font-size:.85rem}
.day .o{margin-top:10px;padding-top:8px;border-top:1px dashed #33405E;font-size:.76rem;color:#C9D2E3;line-height:1.5}
.v{display:inline-block;margin-top:4px;border-radius:999px;padding:1px 10px;font-weight:700;font-size:.72rem}
.v.juste,.v.alerte-juste{background:#1F4D3A;color:#9BE7C4}
.v.fausse-alerte{background:#4D3B1F;color:#F5CF8B}
.v.pic-manqué{background:#5A1D12;color:#FFB59A}
@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}.hero h1{font-size:1.8rem}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><small>Ouagadougou · J+1 à J+7</small><h1>Harmattan</h1>'
    "<p>Prévoir la température maximale des sept prochains jours et repérer les jours de pic de chaleur.</p>"
    '<div class="chips"><span class="chip">Données NASA POWER 1981-2025</span>'
    '<span class="chip">Outil d’aide, pas un bulletin officiel</span>'
    '<span class="chip">Aucune donnée personnelle</span></div></div>', unsafe_allow_html=True)


@st.cache_resource
def charger():
    return pv.charger_artefacts()


@st.cache_data
def donnees():
    """Toute la base NASA POWER nettoyée (1981-2025), indexée par date."""
    return v.charger(pv.RACINE / "data" / "processed" / "nasa_power_propre.csv")


@st.cache_data
def exemple(jour):
    """Les 8 jours consécutifs de la base qui se terminent le jour choisi."""
    df = donnees()
    ex = df.loc[:pd.Timestamp(jour), pv.COLONNES].tail(v.FENETRE_MIN).reset_index()
    ex["date"] = ex["date"].dt.strftime("%Y-%m-%d")      # date lisible, sans heure
    return ex


def periode(jour):
    """Rôle de la période dans le projet : le modèle livré a appris sur les cibles jusqu'au 31/12/2015."""
    an = pd.Timestamp(jour).year
    if an <= 2015:
        return "🟠 Période d’entraînement (1981-2015) : le modèle a appris sur ces jours, les résultats sont trop beaux pour être pris au sérieux."
    if an <= 2020:
        return "🔵 Période de validation (2016-2020) : jours non appris, utilisés pour choisir les modèles et les seuils."
    return ("🟣 Période de test (2021-2025) : jours jamais vus. À regarder pour la démonstration seulement ; "
            "on ne réajuste rien d’après ce qu’on y voit.")


def verdict(alerte, pic_reel):
    if alerte and pic_reel:
        return "alerte juste"
    if alerte:
        return "fausse alerte"
    if pic_reel:
        return "pic manqué"
    return "juste"


art = charger()
df_base = donnees()
SEUIL_PIC = float(art.fiche["entrainement"]["seuil_pic_c"])       # 40,94 °C : P95 de 1981-2015
premier_jour = df_base.index[v.FENETRE_MIN - 1].date()
dernier_jour = df_base.index[-1].date()

st.markdown('<div class="step">Étape 1</div>', unsafe_allow_html=True)
st.subheader("Saisissez 8 jours consécutifs d’observations")
jour = st.date_input("Jour de départ (« aujourd’hui ») — choisissez une date de la base NASA POWER",
                     value=dernier_jour, min_value=premier_jour, max_value=dernier_jour, format="DD/MM/YYYY", key="depart")
st.markdown(f'<p class="note">Le tableau est prérempli avec les 8 vrais jours NASA POWER qui se terminent le '
            f'{pd.Timestamp(jour):%d/%m/%Y} ; modifiez-le librement. Si les 7 jours suivants sont dans la base, '
            f"la prévision est comparée à ce qui a réellement été observé.<br>{periode(jour)}</p>", unsafe_allow_html=True)
tableau = st.data_editor(exemple(jour), num_rows="fixed", hide_index=True, key=f"obs_{jour}", use_container_width=True)
st.markdown('<div class="step">Étape 2</div>', unsafe_allow_html=True)
lancer = st.button("Prévoir J+1 à J+7", type="primary")

if lancer:
    hist = tableau.copy(); hist["date"] = pd.to_datetime(hist["date"]); hist = hist.set_index("date")
    try:
        prev = pd.DataFrame(pv.prevoir(hist, art))
    except ValueError as err:
        st.error(f"Entrée refusée : {err}")
    else:
        if not prev["plausible"].all():
            st.warning("Une prévision est invraisemblable : ne pas l’utiliser.")
        n_pics = int(prev["alerte_pic"].sum())
        # Réalité observée (NASA POWER) pour les dates visées, quand elles sont dans la base
        prev["tmax_observee_c"] = df_base["T2M_MAX"].reindex(pd.to_datetime(prev["date_cible"])).values
        connu = prev["tmax_observee_c"].notna()
        prev["ecart_c"] = (prev["tmax_prevue_c"] - prev["tmax_observee_c"]).round(2)
        prev["pic_reel"] = prev["tmax_observee_c"] > SEUIL_PIC
        prev["verdict"] = [verdict(a, p) if c else "" for a, p, c in zip(prev["alerte_pic"], prev["pic_reel"], connu)]

        st.subheader("Prévisions")
        if n_pics:
            st.markdown(f"**🔥 {n_pics} jour{'s' if n_pics > 1 else ''} de pic possible{'s' if n_pics > 1 else ''}** sur les 7 prochains jours.")
        else:
            st.markdown("**Aucun jour de pic signalé** sur les 7 prochains jours.")
        if connu.any():
            vu = prev[connu]
            st.markdown(f'<div class="step">Prévu contre observé ({int(connu.sum())} jour{"s" if connu.sum() > 1 else ""} '
                        f"connu{'s' if connu.sum() > 1 else ''} dans la base)</div>", unsafe_allow_html=True)
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Erreur moyenne", f"{vu['ecart_c'].abs().mean():.2f} °C")
            c2.metric("Pics réels", int(vu["pic_reel"].sum()))
            c3.metric("Alertes justes", int((vu["verdict"] == "alerte juste").sum()))
            c4.metric("Pics manqués", int((vu["verdict"] == "pic manqué").sum()))
            c5.metric("Fausses alertes", int((vu["verdict"] == "fausse alerte").sum()))
        else:
            st.markdown('<p class="note">Les jours visés sont après la fin de nos données : pas de valeur observée pour comparer. '
                        "Choisissez une date plus ancienne pour voir ce que le modèle aurait prévu.</p>", unsafe_allow_html=True)
        cartes = ""
        for _, r in prev.iterrows():
            chaud = bool(r["alerte_pic"]); date = pd.to_datetime(r["date_cible"]).strftime("%d/%m/%Y")
            obs = ""
            if pd.notna(r["tmax_observee_c"]):
                pic = " · pic réel" if r["pic_reel"] else ""
                obs = (f'<div class="o">Observé : <b>{r["tmax_observee_c"]:.1f} °C</b>{pic}<br>'
                       f'écart {r["ecart_c"]:+.1f} °C<br><span class="v {r["verdict"].replace(" ", "-")}">{r["verdict"]}</span></div>')
            cartes += (f'<div class="day{" hot" if chaud else ""}"><div class="j">J+{int(r["horizon"])}</div><div class="d">{date}</div>'
                       f'<div class="t">{r["tmax_prevue_c"]:.1f}<span class="u"> °C</span></div>'
                       f'<div class="b {"hot" if chaud else "ok"}">{"PIC POSSIBLE" if chaud else "pas de pic"}</div>'
                       f'<div class="e">± {r["erreur_moyenne_attendue_c"]:.1f} °C en moyenne</div>{obs}</div>')
        st.markdown(f'<div class="grid">{cartes}</div>', unsafe_allow_html=True)

        prev["jour"] = pd.to_datetime(prev["date_cible"]).dt.strftime("%d/%m")
        valeurs = pd.concat([prev["tmax_prevue_c"], prev["seuil_alerte_c"], prev["tmax_observee_c"].dropna()])
        bas = float(int(valeurs.min()) - 2)
        haut = float(int(valeurs.max()) + 2)
        prev["plancher"] = bas
        echelle = alt.Scale(domain=[bas, haut], nice=False)
        axe_y = alt.Axis(labelColor="#9AA6BF", titleColor="#9AA6BF", gridColor="#27324B")
        base = alt.Chart(prev).encode(x=alt.X("jour:O", title=None, sort=None, axis=alt.Axis(labelColor="#9AA6BF", labelAngle=0)))
        aire = base.mark_area(opacity=.25, color="#FF8A3D").encode(
            y=alt.Y("tmax_prevue_c:Q", scale=echelle, title="°C", axis=axe_y), y2="plancher:Q")
        ligne = base.mark_line(color="#FF8A3D", strokeWidth=3, point=alt.OverlayMarkDef(size=90, filled=True, color="#FF8A3D")).encode(
            y=alt.Y("tmax_prevue_c:Q", scale=echelle))
        seuil = base.mark_line(color="#8FA3C8", strokeDash=[6, 5], strokeWidth=2).encode(y=alt.Y("seuil_alerte_c:Q", scale=echelle))
        graphe = aire + ligne + seuil
        if connu.any():
            observee = alt.Chart(prev[connu]).encode(x=alt.X("jour:O", sort=None)).mark_line(
                color="#F2EEE6", strokeWidth=2.5, point=alt.OverlayMarkDef(size=70, filled=True, color="#F2EEE6")).encode(
                y=alt.Y("tmax_observee_c:Q", scale=echelle))
            graphe = graphe + observee
        st.altair_chart(graphe.properties(height=300).configure_view(strokeWidth=0)
                        .configure(background="transparent"), use_container_width=True)
        legende_obs = "Courbe blanche : température maximale réellement observée (NASA POWER). " if connu.any() else ""
        st.markdown('<p class="note">Courbe orange : température maximale prévue. ' + legende_obs + "Pointillés : seuil d’alerte. "
                    f"Un pic réel est un jour au-dessus de {SEUIL_PIC:.2f} °C (P95 de 1981-2015). "
                    "L’erreur attendue vient du test 2021-2025 ; au-delà de J+3, le gain sur la climatologie est faible.</p>", unsafe_allow_html=True)
        with st.expander("Voir le détail chiffré"):
            prev["Jour de pic ?"] = prev["alerte_pic"].map({True: "OUI", False: "non"})
            colonnes = ["horizon", "date_cible", "tmax_prevue_c", "seuil_alerte_c", "Jour de pic ?", "erreur_moyenne_attendue_c"]
            if connu.any():
                prev["Pic réel ?"] = [("OUI" if p else "non") if c else "" for p, c in zip(prev["pic_reel"], connu)]
                colonnes += ["tmax_observee_c", "ecart_c", "Pic réel ?", "verdict"]
            st.dataframe(prev[colonnes]
                         .rename(columns={"horizon": "J+", "date_cible": "Date visée", "tmax_prevue_c": "T max prévue (°C)",
                                          "seuil_alerte_c": "Seuil d'alerte (°C)", "erreur_moyenne_attendue_c": "Erreur moyenne attendue (°C)",
                                          "tmax_observee_c": "T max observée (°C)", "ecart_c": "Écart prévu − observé (°C)",
                                          "verdict": "Verdict"}),
                         hide_index=True, use_container_width=True)