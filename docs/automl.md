# AutoML (FLAML) : pas retenu

- Recherche automatique sur 4 familles (LightGBM, XGBoost, forêt aléatoire, arbres extrêmes), 30 s par pli, validation interne chronologique (cv à 3 coupures), métrique PR-AUC.
- Évaluation sur les 4 plis walk-forward, dans les mêmes conditions que le modèle manuel.
- Résultat (PR-AUC moyenne) : 0,766 pour AutoML contre 0,774 pour le modèle manuel (HistGradientBoosting). Écart dans le bruit : AutoML gagne dans 2 plis, perd dans 2.
- Meilleurs modèles trouvés : LightGBM ou XGBoost (gradient boosting), donc la même famille que notre choix manuel.
- Décision : on garde le modèle manuel. Le plafond de performance semble venir de l'information disponible (une station de pluie, pas journalier) plutôt que du choix du modèle.