# Expériences sur les variables d'entrée

## Débit de Talaint (station amont) : pas retenu
- Variables testées : débit du jour, variation depuis la veille, maximum sur 3 jours.
- Comparaison équitable : plis 2 à 4, entraînement à partir de 1993-09-01 pour les deux variantes (Talaint n'existe pas avant).
- Résultat (moyenne) : PR-AUC 0,723 avec Talaint contre 0,719 sans ; rappel sur les premiers jours de crue identique (0,498) ; précision 0,435 contre 0,461.
- Décision : non intégré au pipeline (aucun gain mesurable).
- Hypothèses non vérifiées : temps de parcours inférieur à un jour, ou information déjà contenue dans la pluie de Tachfine et le débit d'Aït Melloul.
- Observation : l'historique long (entraînement depuis 1976) semble aider davantage que l'ajout de Talaint.