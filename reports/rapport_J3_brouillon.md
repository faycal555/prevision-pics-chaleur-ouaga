# Rapport d'exploration des données — Jalon J3
**Projet intégrateur M1 IA · Équipe Bangré · Prévision à court terme des pics de chaleur à Ouagadougou**
Membres : OUEDRAOGO Eugène Golbert, BALIMA Hairatou, SAVADOGO Pengdwendé Faysal · Enseignant : Dr NKUNA WA NKUNA Charles

> Brouillon généré à partir des vraies sorties du notebook `01_exploration.ipynb`. Les passages entre [crochets] sont à compléter par l'équipe. Figures dans `reports/figures/`. À mettre en forme (5 pages max) et à relire en pull request (T10).

## 1. Rappel du cadrage
- **Cible** : température maximale quotidienne `T2M_MAX` (régression) et jour de pic (classification binaire : `T2M_MAX` > P95).
- **Unité d'observation** : un jour à Ouagadougou. **Horizons** : J+1 à J+7.
- **Critère de succès** : sur le test 2021-2025, MAE inférieure d'au moins 10 % à la meilleure référence (persistance, climatologie) et F1 « pic » supérieur.

## 2. Fiche de données
| Question | Réponse |
|---|---|
| Provenance | NASA POWER (Prediction Of Worldwide Energy Resources), point de coordonnées [latitude, longitude utilisées]. Téléchargé le [date] via [API / interface], adresse : [URL]. |
| Composition | Une ligne = un jour. 16 436 lignes, du 1981-01-01 au 2025-12-31, 6 variables météorologiques + la date. |
| Collecte | Données issues d'un modèle de réanalyse (grille), et non de mesures d'une station : elles peuvent différer des relevés de l'Agence nationale de la météorologie. |
| Prétraitement déjà appliqué | Valeurs journalières agrégées par NASA POWER ; [vérifier : code -999 documenté par NASA pour les manquants]. |
| Droits et éthique | Données publiques, non personnelles. [Conditions d'utilisation et licence à vérifier sur le site de NASA POWER ; citer la source dans le README et le rapport.] |
| Limites connues | Réanalyse ≠ station (risque R1, comparaison à NOAA GSOD prévue en S6) ; résolution spatiale grossière ; un seul point ; pas de données au-delà de 2025. |

## 3. Dictionnaire des variables
| Variable | Type | Unité | Signification | Remarques |
|---|---|---|---|---|
| date | Date | AAAA-MM-JJ | Jour du relevé | 1re colonne sans nom dans le fichier brut (« Unnamed: 0 ») |
| T2M | Nombre | °C | Température moyenne de l'air à 2 m | Min 16,16 · max 37,30 |
| T2M_MAX | Nombre | °C | Température maximale de l'air à 2 m | **Variable cible** · min 23,83 · max 44,60 (2024-04-03) |
| T2M_MIN | Nombre | °C | Température minimale de l'air à 2 m | Min 9,33 · max 31,07 |
| RH2M | Nombre | % | Humidité relative à 2 m | Min 5,83 · max 92,90 |
| WS2M | Nombre | m/s | Vitesse du vent à 2 m | Min 0,38 · max 4,84 |
| PRECTOTCORR | Nombre | mm/jour | Précipitations corrigées | 0 à 140,9 ; pluie > 0 sur 56,9 % des jours (cumuls très faibles inclus) |

## 4. Qualité des données (six dimensions)
| Dimension | Contrôle | Résultat |
|---|---|---|
| Complétude | Jours attendus 16 436 ; valeurs manquantes ; codes -999 | 16 436 jours présents, 0 manquant, 0 code -999 |
| Validité | Types, formats de date, domaines (RH2M 0-100, pluie ≥ 0, vent ≥ 0) | 0 date non reconnue, 0 violation |
| Exactitude | T2M_MIN ≤ T2M ≤ T2M_MAX | 0 incohérence |
| Cohérence | Une seule écriture des dates et des unités | Conforme |
| Unicité | Doublons de date | 0 |
| Actualité | Fin de série | 2025-12-31 |

## 5. Journal de nettoyage
| Étape | Défaut constaté | Décision | Lignes |
|---|---|---|---|
| 1 | Première colonne sans nom | Renommée « date » | 16 436 |
| 2 | Dates non reconnues | Aucune | 0 |
| 4 | Codes -999 | Aucun trouvé (le script les remplace par NaN si présents) | 0 |
| 5 | Doublons de date | Aucun | 0 |
| 6 | Jours absents | Calendrier complet | 0 |
| 7 | Valeurs physiquement impossibles | Aucune | 0 |
| 8 | `T2M_MAX` signalées par l'IQR | 3 valeurs basses (24,70 le 1986-07-28 ; 24,81 le 2013-12-15 ; 23,83 le 2016-01-05), plausibles : jours pluvieux ou harmattan frais. **Conservées** | 3 |
| 9-10 | Valeurs manquantes | Rien à traiter ; règle : trous ≤ 2 jours interpolés, plus longs laissés vides | 0 |

Aucune température élevée n'est signalée par l'IQR (borne haute 45,0 °C, maximum 44,6 °C). Les pics de chaleur sont des événements réels et sont conservés : ils constituent la cible.

## 6. Ce que les données nous apprennent
1. **Distribution** (fig. 1) : `T2M_MAX` a pour moyenne 35,0 °C et écart-type 3,5 °C.
2. **Saisonnalité** (fig. 2) : `T2M_MAX` moyenne la plus élevée en avril (39,8 °C), la plus basse en août (31,1 °C). Les jours de pic se concentrent de février à juin : 0 en janvier, 12 en février, 185 en mars, 472 en avril, 238 en mai, 14 en juin, 0 de juillet à décembre.
3. **Seuil de pic** : P95 de `T2M_MAX` sur 1981-2015 = **40,94 °C**. Part de jours de pic : 5,01 % en entraînement, **7,39 %** en validation (2016-2020), **8,00 %** en test (2021-2025) (fig. 3). 327 épisodes de pic, d'une durée moyenne de 2,8 jours (maximum 17).
4. **Dépendance temporelle** (fig. 4) : autocorrélation de `T2M_MAX` de 0,86 à J-1, 0,79 à J-2, puis 0,71 à J-7.
5. **Relations** (fig. 4) : `T2M_MAX` est liée négativement à l'humidité (-0,52) et aux précipitations (-0,37), positivement au vent (0,25) et à `T2M_MIN` (0,40).

## 7. Conséquences pour le projet
- **La cible peut être construite** : aucune donnée manquante, seuil défini sans fuite.
- **Risque R5 confirmé** : la part de pics dépasse 5 % après 2015 (7,4 % puis 8,0 %). La classe n'est donc pas stable : la F1 sur le test sera calculée sur une proportion plus élevée qu'à l'entraînement. [Proposition de modification du cadrage : conserver le P95 de 1981-2015 comme seuil officiel, et documenter la dérive ; seuil glissant à discuter en J5.]
- **Persistance forte** : la référence « persistance » sera difficile à battre à J+1 ; le gain de 10 % est plus plausible à J+3 et au-delà, ce qui est cohérent avec R2.
- **Variables utiles** : humidité, précipitations et vent apportent une information complémentaire ; le jour de l'année est indispensable (saisonnalité marquée).
- **Précaution** : toute transformation apprise (seuil, climatologie) se calcule sur 1981-2015 uniquement.

## 8. Conformité (annexe B)
| Question | Oui / Non | Commentaire |
|---|---|---|
| Licence ou autorisation d'utilisation connue et documentée ? | [Oui/Non] | NASA POWER : [citer les conditions d'utilisation après vérification] |
| Licence compatible avec l'usage prévu (y compris commercial) ? | [Oui/Non] | Outil présenté comme pédagogique |
| Sources citées dans le README et le rapport ? | [Oui/Non] | À faire |
| Données personnelles ? | Non | Données météorologiques agrégées |
| Si oui : nécessaires, consentement, pseudonymisation | Sans objet | |
| Données sensibles absentes ? | Oui | |
| Données personnelles exclues de Git (.gitignore) ? | Sans objet | Le fichier brut est léger ; vérifier la taille avant de le versionner |
| Données personnelles exclues des services hébergés à l'étranger ? | Sans objet | |
| Suppression en fin de projet prévue ? | Sans objet | Pas de donnée personnelle |
