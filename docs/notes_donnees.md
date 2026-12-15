# Notes sur les donnees : decisions

## Cible
Y(t) = 1 si le debit moyen d'Ait Melloul du jour t+1 depasse le seuil S, sinon 0.
S = quantile 95 % du debit sur la periode d'entrainement (6,06 m3/s sur 1976-2012).

## Periode d'etude
Du 1er septembre 1976 au 31 aout 2024.
Annees 1970-1976 exclues : ecoulement permanent (mediane 37,5 m3/s en 1971,
365 jours > 1 m3/s, jamais plus de 54 m3/s) puis longue decrue de 1974-1975.
Ce n'est pas le regime d'oued a predire. La cause n'est pas dans les donnees.

## Particularites
- Le debit est nul 80 % du temps (oued).
- Les crues sont rares et regroupees en episodes de quelques jours.
- Jours de crue par annee hydrologique : 88 (1988-89), 87 (1995-96), 0 a 7 depuis 2012.
- Risque de non-stationnarite : la relation pluie-debit a pu changer
  (hypotheses non verifiees : secheresse, ouvrages).

## Validation prevue
Validation chronologique par blocs (walk-forward), 4 plis de 6 annees
hydrologiques entre 1994 et 2017, puis test final 2018-2023 (13 jours de crue).
Les scores sont rapportes par pli et en moyenne.