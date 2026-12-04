# Prévision à court terme des pics de chaleur à Ouagadougou

Projet intégrateur — Master 1 Intelligence artificielle, Université Aube Nouvelle (2025-2026).
Équipe **Bangré** : OUEDRAOGO Eugène Golbert, BALIMA Hairatou, SAVADOGO Pengdwendé Faysal.
Enseignant : Dr NKUNA WA NKUNA Charles.

L'outil prévoit la température maximale quotidienne (`T2M_MAX`) de **J+1 à J+7** au point NASA POWER de Ouagadougou
et signale les **jours de pic** (T2M_MAX > 40,94 °C, 95e centile de 1981-2015). Il aide les acteurs de la santé à décider,
en fin de semaine, s'ils publient une mise en garde contre la chaleur pour la semaine suivante.

> ⚠️ **Outil pédagogique.** Ce n'est pas un bulletin météorologique officiel. L'absence d'alerte ne garantit
> pas l'absence de chaleur dangereuse.

## Résultats en bref (test 2021-2025, mesuré une seule fois au J5)

| Horizon | J+1 | J+2 | J+3 | J+4 | J+5 | J+6 | J+7 |
|---|---|---|---|---|---|---|---|
| Erreur moyenne MAE (°C) | 1,14 | 1,36 | 1,45 | 1,48 | 1,53 | 1,55 | 1,56 |
| Gain sur la meilleure référence | 12,7 % | 19,3 % | 14,3 % | 12,3 % | 9,8 % | 8,5 % | 8,0 % |
| F1 « pic » | 0,68 | 0,60 | 0,61 | 0,59 | 0,56 | 0,59 | 0,54 |

Critère technique (au moins 10 % de mieux que la persistance ou la climatologie) : atteint de J+1 à J+4, pas au-delà.
Au J6, aucune amélioration (variables en plus, cible en anomalie, classification du pic, réseau de neurones) n'a battu
nettement ces modèles : le prototype garde ceux du J5 (voir `reports/conclusion_J6.md`).

## Démarrage rapide (test du voisin)

Prérequis : Python 3.14 et Git. Toutes les commandes se lancent **depuis la racine du dépôt**.

```bash
git clone https://github.com/faycal555/prevision-pics-chaleur-ouaga.git
cd prevision-pics-chaleur-ouaga
python -m venv .venv
.venv\Scripts\activate                     # Windows ; Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                           # tous les tests doivent passer
uvicorn src.api:app --port 8000            # API : http://127.0.0.1:8000/docs
```

Dans un deuxième terminal : `streamlit run src/interface.py` ouvre l'interface (8 jours d'observations préremplis,
bouton « Prévoir J+1 à J+7 »).

Exemple d'appel de l'API (fichier `exemple_requete.json` fourni) :

```bash
curl -X POST http://127.0.0.1:8000/prevision -H "Content-Type: application/json" -d @exemple_requete.json
```

Sous PowerShell : `Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/prevision -ContentType "application/json" -InFile exemple_requete.json`,
ou le bouton « Try it out » de `/docs`.

L'API prend **au moins 8 jours consécutifs** d'observations (`date, T2M, T2M_MAX, T2M_MIN, RH2M, WS2M, PRECTOTCORR`) et renvoie,
pour chaque horizon : température prévue, seuil d'alerte, alerte oui/non, **erreur moyenne attendue**, modèle.
Une entrée invalide (humidité 150 %, jour manquant, moins de 8 jours, horizon 9…) est refusée avec le code 422 et un message clair.

| Point d'accès | Rôle |
|---|---|
| `GET /sante` | État du service |
| `GET /fiche` | Fiche du modèle (données, empreintes, versions, performance, limites) |
| `POST /prevision` | Prévisions J+1 à J+7 à partir de 8 jours d'observations |

## Reproduire le projet de bout en bout

```bash
python src/nettoyage.py              # J3 : data/raw -> data/processed + reports/journal_de_nettoyage.csv
python src/histogrammes.py           # J3 : figure 1
python src/exploration.py            # J3 : figures 4 et 5 + reports/chiffres_exploration.json
python src/entrainement.py           # J4 : références et modèles en validation -> reports/journal_experiences.csv
python src/evaluation.py choix       # J5 : modèle et seuil d'alerte choisis sur la validation -> reports/choix_modele_seuil.csv
python src/evaluation.py test        # J5 : test 2021-2025, une seule fois (fait le 30/11/2026 : refuse de se relancer)
python src/rapport_j5_pdf.py         # J5 : reports/rapport_J5.pdf, recalculé depuis reports/predictions_test.csv
python src/amelioration.py           # J6 : comparaison des améliorations -> reports/comparaison_j6.csv (+ journal)
python src/entrainer.py              # J7 : models/modeles.joblib + models/fiche_modele.json
```

Notebooks (à ouvrir depuis le dossier `notebooks/`, car ils lisent `../src` et `../reports`) :
`01_exploration` (J3), `02_modelisation` (J4), `03_evaluation` (J5, lit `reports/predictions_test.csv` sans réentraîner),
`04_amelioration` (J6).

## Tableau de bord des prévisions 2016-2020

En complément du prototype, un tableau de bord consulte les prévisions déjà calculées sur la période de validation
(modèles et seuils du J5, et la persistance pour comparer). Il n'utilise que la bibliothèque standard.

```bash
python src/previsions.py             # data/processed/previsions.csv (contrat docs/contrat_interface.md)
python src/base_donnees.py           # data/processed/bangre.sqlite (tables previsions et alertes)
python src/tableau_de_bord.py        # puis ouvrir http://127.0.0.1:8050
```

Points d'accès : `/api/sante`, `/api/previsions/derniere`, `/api/previsions?date=AAAA-MM-JJ`, `/api/alertes?depuis=AAAA-MM-JJ`,
avec `modele=modele_j5` (par défaut) ou `modele=persistance`.

## Les gestes de reproductibilité

1. **Code versionné** : Git, une branche par personne, pull request ; le journal des expériences note le commit ;
   étiquette `v1.0` sur la version livrée.
2. **Graines fixées** : 42 partout (`src/entrainement.py`, `src/modeles.py`, bootstrap).
3. **Versions figées** : `requirements.txt` (versions exactes), recopiées dans la fiche du modèle.
4. **Empreinte des données** : SHA-256 du fichier de données dans `models/fiche_modele.json` ; le service vérifie
   aussi l'empreinte du fichier modèle avant de le lire.
5. **Docker (facultatif)** : `Dockerfile` fourni, non testé (Docker n'est pas installé sur nos ordinateurs).

## Données

| Élément | Valeur |
|---|---|
| Source | NASA POWER (Prediction Of Worldwide Energy Resources), API quotidienne « daily point », https://power.larc.nasa.gov |
| Point | 12,37° N ; 1,52° O (Ouagadougou) |
| Période | 01/01/1981 au 31/12/2025, 16 436 jours, aucune donnée personnelle |
| Variables | T2M, T2M_MAX, T2M_MIN (°C), RH2M (%), WS2M (m/s), PRECTOTCORR (mm/jour) |
| Date de téléchargement | 03/11/2026 |
| Conditions d'utilisation | Données publiques, en accès libre ; aucune licence nommée. Le projet POWER demande de citer sa référence avec la version et la date d'accès, et d'être informé des publications (https://power.larc.nasa.gov/docs/referencing/). |

Découpage chronologique figé : entraînement 1981-2015, validation 2016-2020, test 2021-2025 (utilisé une seule fois, au J5).
Le fichier brut (`data/raw/`) n'est **jamais modifié** : toute transformation passe par un script de `src/`.

**Citation (texte demandé par NASA POWER)** :

> The data was obtained from National Aeronautics and Space Administration (NASA) Langley Research Center's
> Prediction Of Worldwide Energy Resources (POWER) project funded through the NASA Earth Science Division.
>
> The data was obtained from the POWER Project's Daily API on 2026/11/03.

(Le numéro de version de POWER n'a pas été noté au téléchargement.)

## Organisation du dépôt

```
data/raw/ data/processed/     données brutes (intouchables) et nettoyées
src/variables.py              variables et cibles : une seule définition, pour l'entraînement et le service
src/nettoyage.py histogrammes.py exploration.py             J3
src/entrainement.py evaluation.py rapport_j5_pdf.py          J4 et J5
src/amelioration.py modeles.py                               J6
src/entrainer.py prevision.py api.py interface.py surveillance.py   prototype J7
src/previsions.py base_donnees.py tableau_de_bord.py         tableau de bord 2016-2020 (+ web/index.html)
models/                       modeles.joblib + fiche_modele.json (recréés par src/entrainer.py)
notebooks/                    01 exploration · 02 modélisation · 03 évaluation · 04 amélioration
reports/                      journal des expériences, choix du modèle, comparaisons, figures
docs/                         contrat d'interface, journal de bord, surveillance, script de la vidéo
tests/                        variables, prototype, prévisions, tableau de bord
```

## Sécurité et limites

- **Fichier joblib** : il peut exécuter du code quand on le lit. Ne chargez jamais un fichier de modèle venu d'ailleurs.
  Le service refuse un fichier dont l'empreinte ne correspond pas à la fiche. Un modèle sauvegardé avec une autre version
  de scikit-learn peut échouer : dans ce cas, relancer `python src/entrainer.py`.
- **Limites du modèle** : un seul point de réanalyse (pas une station) ; pics sous-estimés de 1 à 2,4 °C en moyenne ;
  gain faible au-delà de J+3 ; seuil de pic figé sur 1981-2015 alors que la part de pics augmente (5,0 % → 7,4 % → 8,0 %).
- **Erreur annoncée** : valable pour le modèle entraîné jusqu'en 2015 (livré par défaut). Après
  `python src/entrainer.py --jusqua 2025-12-31`, il faut remesurer sur des données jamais vues.
- **Surveillance** : `docs/surveillance.md`.

## Règles de l'équipe

- On ne travaille jamais directement sur `main` : une branche par personne ou par tâche.
- Toute modification passe par une pull request ; message de commit explicite ; `git pull` avant de commencer.
- Un notebook = un auteur ; le code partagé va dans `src/`.
- Pas de mots de passe ni de clés d'API dans Git ; aucune donnée brute modifiée.
