# Contrat d'interface — fichier de prévisions (B6)

Responsable : SAVADOGO Pengdwendé Faysal · Version 2 (jalon J7 : seuil d'alerte par horizon, réglé au J5)

Le modèle écrit un fichier `data/processed/previsions.csv`. L'API et l'application web le lisent tel quel.
Toute modification de ce format passe par une pull request relue par les trois membres.

## Format

- Encodage UTF-8, séparateur `,`, point décimal `.`, une ligne d'en-tête.
- Une ligne = une prévision pour une date cible, émise un jour donné.
- Pour chaque date d'émission : exactement 7 lignes (horizons 1 à 7).

| Colonne | Type | Exemple | Signification |
|---|---|---|---|
| `date_emission` | date `AAAA-MM-JJ` | `2025-04-06` | Jour J : dernières données utilisées (soir du jour J) |
| `date_cible` | date `AAAA-MM-JJ` | `2025-04-08` | Jour prévu = `date_emission` + `horizon` |
| `horizon` | entier 1 à 7 | `2` | Nombre de jours entre émission et cible |
| `tmax_predite` | décimal (°C), 1 décimale | `41.8` | Température maximale prévue (T2M_MAX) |
| `seuil_pic` | décimal (°C), 2 décimales | `39.30` | Seuil d'alerte utilisé pour la ligne : 40,94 °C (95e centile 1981-2015) pour la persistance ; seuil réglé sur la validation au J5 pour `modele_j5` (38,3 à 40,0 °C selon l'horizon) |
| `alerte_pic` | entier 0 ou 1 | `1` | 1 si `tmax_predite > seuil_pic` |
| `modele` | texte | `persistance` | Nom du modèle : `modele_j5` (modèles retenus au J5) ou `persistance` |

## Exemple

```csv
date_emission,date_cible,horizon,tmax_predite,seuil_pic,alerte_pic,modele
2020-04-02,2020-04-05,3,40.1,39.3,1,modele_j5
2020-04-02,2020-04-03,1,41.2,40.94,1,persistance
```

## Règles

- Le jour de pic reste défini par T2M_MAX > 40,94 °C. Le seuil d'alerte du modèle est plus bas parce que la régression sous-estime les pics (voir le rapport J5).
- Aucune valeur manquante : une prévision impossible n'est pas écrite.
- L'application affiche toujours `seuil_pic` en °C et l'avertissement « outil pédagogique, pas un bulletin météo officiel ».
