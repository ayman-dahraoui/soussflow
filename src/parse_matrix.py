"""Lecture d'un fichier annuel ABH (matrice jours x mois, année hydrologique sept -> août)."""
import calendar
import re

import pandas as pd

MOIS = {"septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12, "janvier": 1, "février": 2,
        "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7, "août": 8}
# Codes de la légende du fichier : T = traces, G = gouttes (pluie négligeable), M = manquante
CODES = {"T": 0.0, "G": 0.0, "M": float("nan")}


def parse_year_file(path) -> pd.Series:
    raw = pd.read_excel(path, header=None)

    # 1) Année hydrologique : on cherche une cellule du type "1968/1969"
    start = None
    for v in raw.stack():
        m = re.fullmatch(r"\s*(\d{4})\s*/\s*(\d{4})\s*", str(v))
        if m:
            start = int(m.group(1))
            break
    if start is None:
        raise ValueError(f"{path}: année hydrologique (ex. 1968/1969) introuvable")

    # 2) Ligne d'en-tête : celle qui contient 'Jour' puis les noms de mois
    header_row = next(i for i in range(len(raw)) if str(raw.iat[i, 1]).strip().lower() == "jour")
    col_month = {j: MOIS[str(raw.iat[header_row, j]).strip().lower()]
                 for j in range(raw.shape[1]) if str(raw.iat[header_row, j]).strip().lower() in MOIS}

    # 3) Une valeur par (jour, mois) ; on ne garde que les dates qui existent vraiment
    out = {}
    for i in range(header_row + 1, header_row + 32):
        day = pd.to_numeric(raw.iat[i, 1], errors="coerce")
        if pd.isna(day):
            break
        for j, month in col_month.items():
            year = start if month >= 9 else start + 1
            if int(day) > calendar.monthrange(year, month)[1]:
                continue  # ex. 30 février : la case existe dans le tableau mais pas dans le calendrier
            cell = raw.iat[i, j]
            if isinstance(cell, str):
                cell = CODES.get(cell.strip().upper(), pd.to_numeric(cell, errors="coerce"))
            out[pd.Timestamp(year, month, int(day))] = float(cell) if pd.notna(cell) else float("nan")
    return pd.Series(out).sort_index()