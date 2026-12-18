# Model Card : soussflow-crue-j1 (version 2, alias `candidate`)

## Résumé
Modèle qui prédit, pour le lendemain (J+1), si le débit de l'oued à la station d'Aït Melloul (bassin Souss-Massa) dépassera un seuil de crue. Projet pédagogique (module MLOps, EMSI).

## Usage prévu et hors périmètre
- Prévu : démonstration d'une chaîne MLOps complète (données, suivi, registre, explicabilité) et exploration de la prévision de crue à J+1.
- Hors périmètre : toute décision de sécurité réelle (alerte aux populations, gestion d'ouvrages) sans validation hydrologique indépendante.

## Données
- Sources : data.gov.ma, Agence du Bassin Hydraulique de Souss-Massa (licence ODbL). 6 séries journalières : pluie (Tachfine, ABHSMD, Talaint, Aït Melloul) et débit (Talaint, Aït Melloul).
- Utilisées par le modèle : pluie de Tachfine et débit d'Aït Melloul uniquement. Période d'étude : 1976-09-01 à 2024-08-31 (1970-1976 exclue : régime de débit permanent, cause non déterminée).
- Cible : crue si le débit de demain dépasse le P95 du débit de la période d'entraînement (seuil recalculé pour chaque entraînement : 6,0 à 8,4 m³/s selon le pli, 3,9 m³/s pour le modèle final). Définition propre au projet, pas une définition officielle.
- Variables (13) : pluie du jour et cumuls sur 3, 7, 14 et 30 jours ; débit du jour, retards de 1 à 3 jours, variation, maximum sur 7 jours ; saison (sinus et cosinus). Un test automatique vérifie l'absence de fuite d'information du futur.

## Modèle
HistGradientBoostingClassifier (scikit-learn), sans pondération des classes ; seuil de décision 0,10 choisi sur les plis de validation (critère F2). Suivi et registre : MLflow.

## Évaluation
Validation walk-forward (4 plis chronologiques de 6 ans, 1994-2018) :

| Pli | PR-AUC modèle | PR-AUC baseline | Précision | Rappel | Rappel sur les premiers jours de crue |
|---|---|---|---|---|---|
| 1 (1994-2000) | 0,890 | 0,876 | 0,75 | 0,91 | 0,33 |
| 2 (2000-2006) | 0,701 | 0,615 | 0,50 | 0,84 | 0,55 |
| 3 (2006-2012) | 0,797 | 0,717 | 0,61 | 0,85 | 0,47 |
| 4 (2012-2018) | 0,707 | 0,601 | 0,30 | 0,78 | 0,50 |
| Moyenne | 0,774 | 0,702 | | | 0,46 |

Baseline = règle de persistance (crue demain si le débit d'aujourd'hui dépasse déjà le seuil).

Test final (2018-2024, jamais utilisé pour régler le modèle) : PR-AUC 0,659 contre 0,661 pour la baseline (égalité), précision 0,27, rappel 0,85, rappel sur les premiers jours de crue 0,60 (3 sur 5). Seulement 13 jours de crue : trop peu pour conclure. C'est pourquoi l'alias `champion` n'a pas été attribué.

Autres essais : le débit de la station amont Talaint et une recherche automatique (FLAML) n'améliorent pas les résultats (voir `docs/experiences.md`, `docs/automl.md`).

## Explicabilité (SHAP)
Le débit pèse environ 82 % de l'influence (le débit du jour à lui seul environ 58 %), la pluie de Tachfine environ 14 %, la saison environ 3 %. Les effets vont dans le sens attendu : débit élevé ou en hausse, pluie récente et sol humide augmentent la probabilité de crue. Les variables de débit et de cumul de pluie sont corrélées : leurs effets individuels sont à lire par groupe. Les importances SHAP décrivent le comportement du modèle, pas des relations de cause à effet. Voir `reports/shap_beeswarm.png`.

## Limites et risques
- Le modèle ressemble beaucoup à la règle de persistance : il détecte environ 84 % des crues mais seulement environ 46 % de leurs premiers jours.
- Beaucoup de fausses alertes : environ une alerte sur deux est juste.
- Une seule station de pluie : la pluie tombée ailleurs sur le bassin est invisible.
- Non-stationnarité : de très nombreux jours de crue en 1988-89 et 1995-96, 0 à 7 par an depuis 2012. Le seuil et le comportement du modèle dépendent de la période d'entraînement ; la performance future n'est pas garantie.
- Peu de crues dans les plis récents (27 dans le pli 4) et dans le test final (13) : métriques fragiles.
- Un jour de débit manquant (29/02/2020) : la baseline compte alors zéro ; le modèle accepte les valeurs manquantes.

## Reproduire
`dvc repro`, puis `python -m src.train`, `python -m src.register`, `python -m src.explain` (voir README).