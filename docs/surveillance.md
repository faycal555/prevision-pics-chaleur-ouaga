# Surveillance du modèle en service (demi-page, jalon J7)

**Ce qu'on journalise.** Chaque appel valide de l'API écrit une ligne par horizon dans `logs/requetes.csv` : horodatage, dernier jour d'observation, horizon, date visée, température prévue, alerte oui/non. Aucune donnée personnelle n'est enregistrée ; les entrées refusées (422) ne sont pas journalisées.

**Ce qu'on compare.** Quand les températures du jour visé sont connues (nouveau téléchargement NASA POWER), `python src/surveillance.py <fichier_observé.csv>` calcule, par horizon, l'erreur moyenne (MAE) des prévisions réellement servies et la compare à l'erreur attendue de la fiche (`models/fiche_modele.json`, mesurée sur le test 2021-2025 : 1,15 °C à J+1, jusqu'à environ 1,6 °C à J+7).

**Seuil d'alerte (fixé à l'avance).** Si la MAE récente d'un horizon dépasse **deux fois** l'erreur attendue, le script affiche « ALERTE : réentraîner / enquêter ». Un test automatique (`test_surveillance_declenche_l_alerte_quand_l_erreur_double`) vérifie ce comportement. Sur peu de jours (moins de 30 prévisions par horizon) l'erreur est bruitée : on attend d'avoir assez de points avant de conclure.

**Que faire en cas d'alerte.** (1) Vérifier d'abord les données : trous, unités, valeur aberrante, changement de format du fournisseur. (2) Si les données sont saines, réentraîner avec `python src/entrainer.py --jusqua <date>` sur les années récentes, puis **remesurer** la performance sur des données jamais vues avant de remplacer le modèle ; garder l'ancien modèle et la fiche pour pouvoir revenir en arrière. (3) Noter l'épisode dans le journal du projet.

**Dérive des données (data drift).** Deux dérives sont déjà connues : la part de jours de pic passe de 5,0 % (1981-2015) à 7,4 % (2016-2020) puis 8,0 % (2021-2025), et le réchauffement déplace la distribution. À surveiller chaque année : moyenne de `T2M_MAX`, part de jours au-dessus de 40,94 °C, biais moyen des prévisions les jours de pic (actuellement −1 à −2,4 °C). Une dérive du biais est un signal de réentraînement avant même que la MAE ne double.

**En MLOps professionnel.** Ce que nous faisons à la main (journalisation, comparaison, seuil, réentraînement, fiche versionnée) est automatisé par une chaîne planifiée : collecte quotidienne des observations, calcul de l'erreur glissante, alerte envoyée à l'équipe, réentraînement déclenché sur seuil, validation puis déploiement contrôlé. Nous ne le mettons pas en place ici : le prototype est pédagogique.
