# Conclusion du jalon J6 (une page) : quel modèle pour le prototype, et pourquoi

**Résultat.** Aucune des améliorations testées (9 variables d'humidité, pluie, amplitude et maximum récent ; cible en anomalie ; classification directe du pic ; réseau de neurones) ne bat nettement les modèles du J5. Sur 21 comparaisons de régression avec le modèle du J5 en validation 2016-2020, **2 sont favorables** (boosting à J+2, gain 1,5 %, soit ~0,02 °C), **5 défavorables**, **14 non concluantes**. Deux gains sur 21 essais, c'est ce que le hasard produit. Le biais sur les jours de pic reste de −1,0 à −2,4 °C. Le réseau de neurones est moins bon (MAE 1,65 contre 1,52 °C à J+3) et plus coûteux (1,5 s et 125 Ko contre 0,013 s et 2,7 Ko pour Ridge).

**Décision.** Le prototype garde les modèles du J5 : gradient boosting à J+1 et J+2, Ridge sur 14 variables de J+3 à J+7, avec les seuils d'alerte du J5. Raisons : (1) aucune amélioration solide ; (2) modèles plus simples et rapides ; (3) leur erreur est déjà mesurée honnêtement sur le test au J5, ce qui permet d'annoncer l'erreur attendue sans réutiliser le test.

**Classification du pic.** Le classifieur pondéré déplace le compromis (rappel 0,86-0,99, précision 0,29-0,54 pour le boosting) sans améliorer le F1 : c'est un choix d'usage possible (alerter plus large), pas un gain de qualité.

**Limites et honnêteté.** Le test 2021-2025 a servi une fois au J5 et n'est plus neuf : aucune décision du J6 ne s'appuie sur lui. Seulement 135 jours de pic en validation : les intervalles du F1 sont larges. Le seuil de pic est figé sur 1981-2015 alors que la part de pics augmente.

**Suite.** Constituer un lot final jamais vu (données NASA POWER de 2026, rangées à part et ouvertes une seule fois pour le rapport final) ; surveiller le modèle en service (docs/surveillance.md).
