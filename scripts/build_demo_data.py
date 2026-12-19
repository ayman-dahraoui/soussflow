"""Prepare les donnees de la page de demonstration (app/demo/data.json).

La page a besoin de la pluie et du debit journaliers de juillet 2018 a
aout 2024 : 40 jours avant le premier jour choisissable (septembre 2018),
puis toute la periode de test.

Lancer depuis la racine du projet :
    python scripts/build_demo_data.py
"""
import json
from pathlib import Path

import pandas as pd

DEBUT = "2018-07-01"
FIN = "2024-08-31"

racine = Path(__file__).resolve().parent.parent
fichier_daily = racine / "data" / "processed" / "daily.csv"
fichier_meta = racine / "models" / "current" / "model_meta.json"
sortie = racine / "app" / "demo" / "data.json"

daily = pd.read_csv(fichier_daily)
print("Colonnes de daily.csv :", list(daily.columns))

# La colonne des dates : "date" si elle existe, sinon la premiere colonne
col_date = "date" if "date" in daily.columns else daily.columns[0]
daily[col_date] = pd.to_datetime(daily[col_date])
daily = daily.set_index(col_date).sort_index()

for col in ["pluie_tachfine", "debit_ait_melloul"]:
    if col not in daily.columns:
        raise SystemExit("Colonne introuvable : " + col + " (voir la liste ci-dessus)")

# Un jour par ligne, meme les jours absents (ils deviennent null)
jours = pd.date_range(DEBUT, FIN, freq="D")
daily = daily.reindex(jours)


def vers_liste(serie):
    # NaN -> None (null en JSON), valeurs arrondies a 3 decimales
    return [None if pd.isna(v) else round(float(v), 3) for v in serie]


meta = json.loads(fichier_meta.read_text(encoding="utf-8"))
resultat = {
    "debut": DEBUT,
    "seuil_crue": meta["seuil_crue"],
    "seuil_decision": meta["seuil_decision"],
    "pluie": vers_liste(daily["pluie_tachfine"]),
    "debit": vers_liste(daily["debit_ait_melloul"]),
}

sortie.parent.mkdir(parents=True, exist_ok=True)
sortie.write_text(json.dumps(resultat, separators=(",", ":")), encoding="utf-8")
print("Ecrit :", sortie, "-", len(jours), "jours,", round(sortie.stat().st_size / 1024), "Ko")
