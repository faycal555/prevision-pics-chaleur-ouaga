# Prévision à court terme des pics de chaleur à Ouagadougou

Projet intégrateur — Master 1 Intelligence artificielle, Université Aube Nouvelle (2025-2026).
Équipe **Bangré** : OUEDRAOGO Eugène Golbert, BALIMA Hairatou, SAVADOGO Pengdwendé Faysal.
Enseignant : Dr NKUNA WA NKUNA Charles.

## But du projet

Prévoir la température maximale quotidienne (T2M_MAX) de J+1 à J+7 au point NASA POWER de Ouagadougou
et signaler les jours de « pic de chaleur » (T2M_MAX au-dessus du 95e centile calculé sur 1981-2015).
L'objectif est d'aider les acteurs de la santé à décider, en fin de semaine, s'ils publient une mise en garde
contre la chaleur pour la semaine suivante.

> ⚠️ **Outil pédagogique.** Ce n'est pas un bulletin météorologique officiel. L'absence d'alerte ne garantit
> pas l'absence de chaleur dangereuse.

## Données

| Élément | Valeur |
|---|---|
| Source | NASA POWER (Prediction Of Worldwide Energy Resources), données quotidiennes, https://power.larc.nasa.gov |
| Point | 12,37° N ; 1,52° O (Ouagadougou) |
| Période | 01/01/1981 au 31/12/2025, 16 436 jours |
| Variables | T2M, T2M_MAX, T2M_MIN (°C), RH2M (%), WS2M (m/s), PRECTOTCORR (mm/jour) |
| Date de téléchargement | 03/11/2026 |
| Conditions d'utilisation | Données publiques et non personnelles, en accès libre ; aucune licence nommée. Le projet POWER demande de citer la source et la date d'accès (https://power.larc.nasa.gov/docs/referencing/). |

Le fichier brut est rangé dans `data/raw/` et n'est **jamais modifié**. Toute transformation passe par un script
de `src/` qui écrit dans `data/processed/`.

```bash
python src/nettoyage.py      # nettoyage + reports/journal_de_nettoyage.csv (T2)
python src/histogrammes.py   # reports/figures/fig1_histogrammes.png (T4)
python src/exploration.py    # figures 4 et 5 + reports/chiffres_exploration.json (T7)
```

Découpage chronologique : entraînement 1981-2015, validation 2016-2020, test 2021-2025 (utilisé une seule fois, à la fin).

## Organisation du dépôt

```
README.md            présentation, installation, utilisation
requirements.txt     bibliothèques Python
.gitignore           fichiers à ne pas versionner
data/raw/            données brutes (jamais modifiées)
data/processed/      données préparées par les scripts
notebooks/           01_exploration, 02_modelisation, 03_evaluation (.ipynb)
src/                 code réutilisable (.py)
tests/               tests automatiques (absence de fuite, format des prévisions)
models/              modèles entraînés
reports/             figures et rapports (J3, J5, rapport final)
docs/                plan de projet, contrat d'interface, journal de bord, comptes rendus
```

## Installation

```bash
git clone <adresse-du-depot>
cd <depot>
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

## Règles de l'équipe

- On ne travaille jamais directement sur `main` : une branche par tâche du Kanban (ex. `T4-stats`).
- Toute modification passe par une pull request relue et fusionnée par un autre membre.
- Petits commits fréquents avec un message explicite ; `git pull` avant de commencer.
- Un notebook = un auteur ; sorties effacées avant commit ; le code partagé va dans `src/`.
- Pas de fichiers lourds, de mots de passe ni de clés d'API dans Git.

## Modélisation et évaluation (jalons J4 et J5)

```bash
python src/entrainement.py           # J4 : références et modèles en validation -> reports/journal_experiences.csv
python src/evaluation.py choix       # J5 : modèle et seuil d'alerte choisis sur la validation -> reports/choix_modele_seuil.csv
python src/evaluation.py test        # J5 : test 2021-2025, une seule fois (déjà fait le 30/11/2026, refuse de se relancer)
python src/rapport_j5_pdf.py         # J5 : reports/rapport_J5.pdf, recalculé depuis reports/predictions_test.csv
```

Notebooks : `02_modelisation.ipynb` (J4) et `03_evaluation.ipynb` (J5). Le notebook 03 lit `reports/predictions_test.csv` :
il ne réentraîne rien sur le test.

## Lancer l'application (jalon J4, tranche verticale)

Aucune installation supplémentaire : l'API et la base utilisent la bibliothèque standard de Python.

```bash
python src/nettoyage.py      # data/raw -> data/processed/nasa_power_propre.csv
python src/previsions.py     # data/processed/previsions.csv (contrat docs/contrat_interface.md)
python src/base_donnees.py   # data/processed/bangre.sqlite (tables previsions et alertes)
python src/api.py            # puis ouvrir http://127.0.0.1:8000
```

| Point d'accès | Rôle |
|---|---|
| `GET /` | Page web : prévision à 7 jours, seuil de pic en °C, avertissement |
| `GET /api/sante` | État du service et période disponible |
| `GET /api/previsions/derniere` | Les 7 prévisions de la dernière émission |
| `GET /api/previsions?date=AAAA-MM-JJ` | Les 7 prévisions émises ce jour-là |
| `GET /api/alertes?depuis=AAAA-MM-JJ` | Les alertes émises |

Paramètre facultatif : `modele=ridge_complet` (par défaut) ou `modele=persistance`.
Démonstration sur la période de validation 2016-2020 : le jeu de test 2021-2025 est réservé au jalon J5.
