# Script de la démonstration vidéo (≤ 2 minutes, jalon J7)

À enregistrer par l'équipe (capture d'écran + voix). Prévoir 2 prises ; viser 1 min 45.

| Temps | À l'écran | À dire |
|---|---|---|
| 0:00–0:15 | README du dépôt | « Notre outil prévoit la température maximale à Ouagadougou de J+1 à J+7 et signale les jours de pic au-dessus de 40,94 °C. C'est un outil pédagogique, pas un bulletin officiel. » |
| 0:15–0:35 | Terminal : `uvicorn src.api:app` puis `streamlit run src/interface.py` | « Une commande lance l'API, une autre l'interface. Les dépendances sont dans requirements.txt. » |
| 0:35–1:10 | Interface : tableau prérempli, clic sur « Prévoir » | « On saisit 8 jours d'observations. L'outil donne la température prévue, le seuil d'alerte, et l'erreur moyenne attendue : 1,1 °C demain, environ 1,5 °C à trois jours. » |
| 1:10–1:25 | Changer une humidité à 150 → message de refus | « Une valeur impossible est refusée avec une explication. » |
| 1:25–1:45 | Terminal : `pytest` (14 tests verts) puis fiche_modele.json | « 14 tests automatiques vérifient la cohérence, les entrées invalides et la reproductibilité. La fiche du modèle indique les données, leur empreinte, les versions et la performance mesurée sur le test. » |
| 1:45–2:00 | Page « Limites » du README | « Limites : un seul point de réanalyse, pics sous-estimés de 1 à 2,4 °C, gain faible au-delà de trois jours. »|

Liste de contrôle avant d'enregistrer : fenêtre du terminal lisible (police agrandie), aucune donnée personnelle visible, chronomètre, vidéo en MP4 déposée où le cours le demande (ne pas la mettre dans Git si elle dépasse quelques Mo : donner le lien).
