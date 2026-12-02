"""Génère reports/rapport_J5.pdf (rapport d'évaluation intermédiaire, 4 pages max).
Les chiffres sont recalculés à partir de reports/predictions_test.csv et reports/choix_modele_seuil.csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation as ev

R = ev.RACINE / "reports"; FIG = R / "figures"
# Polices DejaVu : celles du système sous Linux, sinon celles fournies avec matplotlib (Windows, macOS)
F = "/usr/share/fonts/truetype/dejavu/"
if not Path(F, "DejaVuSans.ttf").exists():
    import matplotlib
    F = str(Path(matplotlib.get_data_path(), "fonts", "ttf")) + "/"
for n, f in [("DV", "DejaVuSans.ttf"), ("DVB", "DejaVuSans-Bold.ttf"), ("DVI", "DejaVuSans-Oblique.ttf")]:
    pdfmetrics.registerFont(TTFont(n, F + f))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")
BLEU = colors.HexColor("#1f4e79")
body = ParagraphStyle("b", fontName="DV", fontSize=9.2, leading=11.8, spaceAfter=3.5)
cell = ParagraphStyle("c", parent=body, fontSize=8.0, leading=9.8, spaceAfter=0)
cellb = ParagraphStyle("cb", parent=cell, fontName="DVB", textColor=colors.white)
h1 = ParagraphStyle("h1", fontName="DVB", fontSize=11.5, leading=14, textColor=BLEU, spaceBefore=7, spaceAfter=3.5, keepWithNext=1)
cap = ParagraphStyle("cap", parent=body, fontName="DVI", fontSize=7.6, leading=9.2, alignment=TA_CENTER, textColor=colors.HexColor("#444"))
bul = ParagraphStyle("bul", parent=body, leftIndent=9, bulletIndent=0)
P = lambda t, s=body: Paragraph(t, s)


def table(rows, widths):
    data = [[P(str(c), cellb if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#999")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
          ("BACKGROUND", (0, 0), (-1, 0), BLEU)]
    st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#eef3f8")) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st)); return t


def img(name, w):
    from PIL import Image as PI
    iw, ih = PI.open(FIG / name).size
    return Image(str(FIG / name), width=w * cm, height=w * cm * ih / iw)


# ---------- Calculs ----------
df, clim, P95, base = ev.preparer()
pred = pd.read_csv(ev.PRED_TEST, parse_dates=["date", "date_cible"])
choix = pd.read_csv(ev.CHOIX).set_index("horizon")
reg, cla = [], []
for h, g in pred.groupby("horizon"):
    g = g.sort_values("date_cible"); y = g["y_vrai"].values
    bm, bp, bc = (ev.bilan(y, g[c].values) for c in ["pred_modele", "pred_persistance", "pred_climatologie"])
    ref = "persistance" if bp["MAE"] < bc["MAE"] else "climatologie"
    pref = g["pred_" + ref].values
    idx = ev.indices_blocs(len(y))
    mm = np.abs(g["pred_modele"].values - y)[idx].mean(1); mr = np.abs(pref - y)[idx].mean(1)
    gain = 100 * (1 - mm / mr); gnum = 100 * (1 - bm["MAE"] / min(bp["MAE"], bc["MAE"]))
    reg.append([f"J+{h}", g["modele"].iloc[0], f"{bm['MAE']:.2f} [{ev.ic(mm)[0]:.2f} ; {ev.ic(mm)[1]:.2f}]",
                f"{min(bp['MAE'], bc['MAE']):.2f} ({ref})", f"{gnum:.1f} % [{ev.ic(gain)[0]:.1f} ; {ev.ic(gain)[1]:.1f}]",
                f"{bm['RMSE']:.2f}", f"{bm['Biais']:+.2f}", "oui" if gnum >= 10 else "non"])
    vrai = g["y_vrai"].values > P95; s = choix.loc[h, "seuil_alerte_c"]
    pm, pp = g["pred_modele"].values > s, g["pred_persistance"].values > P95
    f1m, f1p = ev.f1_vectorise(vrai, pm, idx), ev.f1_vectorise(vrai, pp, idx)
    d = f1_score(vrai, pm) - f1_score(vrai, pp); dic = ev.ic(f1m - f1p)
    cla.append([f"J+{h}", f"{s:.1f}", f"{precision_score(vrai, pm):.2f}", f"{recall_score(vrai, pm):.2f}",
                f"{f1_score(vrai, pm):.2f} [{ev.ic(f1m)[0]:.2f} ; {ev.ic(f1m)[1]:.2f}]", f"{f1_score(vrai, pp):.2f}",
                f"{d:+.2f} [{dic[0]:+.2f} ; {dic[1]:+.2f}]", "oui" if dic[0] > 0 else "non"])
p = pred.assign(err=pred["pred_modele"] - pred["y_vrai"]); p["pic"] = p["y_vrai"] > P95
bpic = p.groupby(["horizon", "pic"])["err"].mean().unstack()
npics = int(p[p.horizon == 1]["pic"].sum())

# ---------- Document ----------
doc = BaseDocTemplate(str(R / "rapport_J5.pdf"), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                      topMargin=1.3 * cm, bottomMargin=1.5 * cm, title="Rapport d'évaluation intermédiaire — J5 — Équipe Bangré")
def footer(c, d):
    c.saveState(); c.setFont("DV", 6.8); c.setFillColor(colors.grey)
    c.drawString(1.7 * cm, 0.8 * cm, "Projet intégrateur · M1 IA · Équipe Bangré · Jalon J5 · Rapport d'évaluation intermédiaire")
    c.drawRightString(A4[0] - 1.7 * cm, 0.8 * cm, f"page {d.page}"); c.restoreState()
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f",
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=footer)])
s = []
s.append(P("Rapport d'évaluation intermédiaire — Jalon J5", ParagraphStyle("t", fontName="DVB", fontSize=15, leading=18, alignment=TA_CENTER, textColor=BLEU)))
s.append(P("Prévision à court terme des pics de chaleur à Ouagadougou · Groupe BANGRÉ : OUEDRAOGO Eugène Golbert, BALIMA Hairatou, SAVADOGO Pengdwendé Faysal · "
           "Professeur : Dr NKUNA WA NKUNA Charles · Université Aube Nouvelle · 2025-2026", ParagraphStyle("t2", parent=body, fontSize=7.3, alignment=TA_CENTER, spaceAfter=3)))

s.append(P("1. Rappel", h1))
s.append(P("<b>Tâche</b> : prévoir la température maximale quotidienne <i>T2M_MAX</i> à J+1…J+7 (régression) et alerter les jours de pic (<i>T2M_MAX</i> &gt; 40,94 °C, "
           "95<super>e</super> centile de 1981-2015). <b>Métriques de la fiche de cadrage</b> : MAE et biais ; précision, rappel et F1 de la classe « pic ». "
           "<b>Critère de succès</b> : à chaque horizon, sur le test 2021-2025, MAE inférieure d'au moins 10 % à la meilleure référence (persistance, climatologie) et F1 « pic » supérieur."))

s.append(P("2. Protocole", h1))
s.append(P("<b>Découpage chronologique</b> selon la date de la cible : entraînement 1981-2015, validation 2016-2020, test 2021-2025. Validation croisée : <i>TimeSeriesSplit</i> à 4 plis sur l'entraînement. "
           "<b>Le test a été utilisé une seule fois, le 30 novembre 2026</b> (<i>reports/test_utilise.txt</i>) ; le script refuse de se relancer. Le modèle final est entraîné sur l'entraînement seul. "
           "<b>Liste anti-fuites</b> (annexe C) : toutes les réponses sont « oui » ou « sans objet » (un seul point géographique, donc pas de groupes) ; variables calculées sur le passé et testées automatiquement, "
           "climatologie et seuil P95 calculés sur 1981-2015, transformations dans le pipeline, aucun choix fait en regardant le test, gains modestes (aucun score « trop beau »). "
           "Un KFold mélangé donne une erreur de 1,49 °C pour le Ridge (1,50 en chronologique) et de 1,46 pour le boosting (1,52) : léger optimisme, d'où le découpage chronologique."))

s.append(P("3. Choix du modèle et du seuil (sur la validation)", h1))
rows = [["Horizon", "Modèle retenu", "MAE validation", "Seuil d'alerte (°C)", "F1 validation (seuil)", "F1 validation (persistance)"]]
for h in range(1, 8):
    c = choix.loc[h]
    rows.append([f"J+{h}", c["modele_retenu"], f"{c['mae_validation']:.2f}", f"{c['seuil_alerte_c']:.1f}", f"{c['f1_val_seuil_choisi']:.2f}", f"{c['f1_val_persistance']:.2f}"])
s.append(table(rows, [1.5, 4.0, 2.6, 3.0, 3.3, 3.2]))
s.append(Spacer(1, 2))
s.append(P("<b>Règle fixée avant le test</b> : meilleur MAE de validation ; si d'autres modèles sont à moins d'un écart-type de validation croisée, on prend le plus simple. Résultat : gradient boosting à J+1 et J+2, "
           "Ridge sur 14 variables de J+3 à J+7. <b>Seuil</b> : celui qui maximise le F1 « pic » en validation. Il est plus bas que 40,94 °C parce que les modèles sous-estiment les pics (régression vers la moyenne). "
           "Justification par le coût des erreurs : rater un pic de chaleur (population non prévenue) coûte plus cher qu'une fausse alerte (consigne de prévention inutile mais sans danger)."))

s.append(P("4. Résultats sur le test", h1))
s.append(P("Intervalles de confiance à 95 % par bootstrap par blocs de 30 jours consécutifs (2 000 tirages), car les jours voisins se ressemblent. "
           "<b>Régression</b> (gain = 1 − MAE du modèle / MAE de la meilleure référence) :"))
s.append(table([["Horizon", "Modèle", "MAE modèle [IC 95 %]", "Meilleure référence", "Gain [IC 95 %]", "RMSE", "Biais", "≥ 10 % ?"]] + reg, [1.5, 3.0, 3.0, 3.1, 3.4, 1.1, 1.1, 1.4]))
s.append(Spacer(1, 3))
s.append(KeepTogether([P(f"<b>Alerte « pic »</b> ({npics} jours de pic sur 1 826, soit 8,0 %) contre la persistance (alerte si <i>T2M_MAX</i>(t) &gt; 40,94 °C) :"),
    table([["Horizon", "Seuil °C", "Précision", "Rappel", "F1 modèle [IC 95 %]", "F1 persist.", "Gain F1 [IC 95 %]", "Écart solide ?"]] + cla, [1.5, 1.3, 1.8, 1.4, 3.3, 2.2, 3.7, 2.4])]))
s.append(Spacer(1, 3))
s.append(KeepTogether([Table([[img("fig_j5_mae_horizon_test.png", 8.6), img("fig_j5_f1_horizon_test.png", 8.6)]], colWidths=[8.8 * cm, 8.8 * cm]),
                       P("Figures 1 et 2 — MAE et F1 « pic » par horizon sur le test 2021-2025, avec intervalles de confiance à 95 %.", cap)]))

s.append(P("5. Critères de succès", h1))
s.append(P("<b>Critère MAE (gain d'au moins 10 %)</b> : <b>atteint de J+1 à J+4</b> (12,7 %, 19,3 %, 14,3 %, 12,3 %), <b>non atteint de J+5 à J+7</b> (9,8 %, 8,5 %, 8,0 %). "
           "Les gains sont solides au sens où tous les intervalles excluent zéro, mais à J+3 et au-delà la borne basse est inférieure à 10 % : le critère n'est pas confirmé de façon robuste. "
           "<b>Critère F1 « pic » supérieur</b> : le F1 de l'alerte est supérieur à celui de la persistance à chaque horizon (de +0,02 à +0,11), mais <b>l'écart n'est solide qu'à J+6</b> ; "
           "aux autres horizons l'intervalle du gain contient zéro, on ne peut pas affirmer que l'alerte bat la persistance. "
           "<b>Réponse franche</b> : le critère technique est atteint à J+1…J+4 ; le critère sur le F1 l'est en valeur mais pas de façon démontrée. L'alerte a un bon rappel (0,73 à 0,91) mais une précision moyenne (0,39 à 0,61) : "
           "à J+3, sur 146 pics, 115 sont signalés au prix de 116 fausses alertes."))

s.append(P("6. Analyse des erreurs", h1))
s.append(KeepTogether([img("fig_j5_erreurs.png", 16.8), P("Figure 3 — À J+3 : erreur par mois du jour visé (gauche) et erreur dans le temps (droite).", cap)]))
s.append(P(f"<b>Où et quand.</b> L'erreur est la plus forte de mai à juillet (MAE de 1,9 °C en mai, 1,8 en juin, contre 1,1 à 1,3 °C d'août à décembre à J+3), au début de la saison des pluies. "
           "Par année, 2024 est la plus difficile (MAE 1,61 °C, 13 % de jours de pic) ; 2022 est surestimée en moyenne (biais +0,30). "
           f"<b>Biais.</b> Hors pics, le biais est quasi nul (+0,05 à +0,11 °C). Sur les jours de pic, il vaut {bpic.loc[1, True]:+.1f} °C à J+1 et {bpic.loc[7, True]:+.1f} °C à J+7 : le modèle sous-estime les journées les plus chaudes, ce qui explique le seuil d'alerte abaissé. "
           "<b>Pires cas.</b> Les dix plus grosses erreurs à J+3 sont toutes des surestimations de 6 à 9 °C (prévu 38-41 °C, réel 28-34 °C), surtout en avril-juin. "
           "Hypothèse explicative : un refroidissement brusque lié à la pluie, que le modèle ne peut pas anticiper à trois jours. Elle est cohérente avec les données : la pluie moyenne du jour visé vaut 8,6 mm pour les 50 pires erreurs contre 2,6 mm pour l'ensemble des jours, "
           "et 56 % de ces jours ont plus de 1 mm de pluie contre 33 % de l'ensemble. C'est une explication après coup, la pluie du jour visé n'est pas connue au moment de la prédiction."))

s.append(P("7. Limites et suite", h1))
for t in ["<b>Limites.</b> Un seul point de réanalyse NASA POWER, sans mesures de station. Seulement 146 jours de pic dans le test, donc des intervalles larges sur le F1. Le seuil d'alerte est réglé sur 135 jours de pic de validation. "
          "Le test contient 8 % de pics contre 5 % à l'entraînement (risque de dérive du seuil). Le modèle ne prévoit pas les refroidissements brusques ni l'intensité des pics.",
          "<b>Pistes retenues.</b> (1) Variables de tendance récente de l'humidité et des précipitations pour capter les ruptures ; (2) classification directe du pic avec pondération des classes ; "
          "(3) comparaison avec NOAA GSOD ; (4) modèles de séries temporelles plus riches, jugés sur la validation seule : le test est désormais consommé."]:
    s.append(Paragraph(t, bul, bulletText="•"))
doc.build(s)
