"""Appelle l'API avec les 40 jours qui precedent un debut de crue reel."""
import sys

import httpx
import pandas as pd

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

daily = pd.read_csv("data/processed/daily.csv", index_col="date", parse_dates=True)
seuil = httpx.get(URL + "/health").json()["seuil_crue_m3s"]

q = daily["debit_ait_melloul"]
demain = q.shift(-1)
masque = (q <= seuil) & (demain > seuil) & (daily.index >= "2018-09-01")
d = daily.index[masque][0]
fenetre = daily.loc[d - pd.Timedelta(days=39): d]
jours = [
    {
        "date": str(i.date()),
        "pluie_tachfine": None if pd.isna(r.pluie_tachfine) else float(r.pluie_tachfine),
        "debit_ait_melloul": None if pd.isna(r.debit_ait_melloul) else float(r.debit_ait_melloul),
    }
    for i, r in fenetre.iterrows()
]
rep = httpx.post(URL + "/predict", json={"jours": jours})
print(rep.status_code, rep.json())
print("Debit reel le", (d + pd.Timedelta(days=1)).date(), ":", round(float(demain.loc[d]), 2), "m3/s")
