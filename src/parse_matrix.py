"""Lecture d'un fichier annuel ABH (matrice jours x mois, année hydrologique sept -> août).

Gère les deux mises en page rencontrées :
  * pluie  : colonne « Jour », mois « Septembre ... Août », année « 1968/1969 »
  * débit  : colonne « JOUR », mois « SEP, OCT, ... FEV, MARS, AVRIL, JUILL, AOUT », année « 1970- 1971 »
"""
import calendar
import re
import unicodedata

import pandas as pd

# Les mois sont reconnus par leur début, sans accent ni casse (« Février » et « FEV » -> 'fev')
MOIS_PREFIXES = [("sep",9),("oct",10),("nov",11),("dec",12),("jan",1),("fev",2),
                 ("mar",3),("avr",4),("mai",5),("juin",6),("jun",6),
                 ("juil",7),("jul",7),("aou",8)]
# Codes de la légende : T = traces, G = gouttes (négligeable), M = manquante
CODES = {"T": 0.0, "G": 0.0, "M": float("nan")}
YEAR_RE = re.compile(r"\s*(\d{4})\s*[/-]\s*(\d{4})\s*")


def _norm(x) -> str:
    s = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode()
    return s.strip().lower()


def _month_of(x):
    s = _norm(x)
    for prefix, num in MOIS_PREFIXES:
        if s.startswith(prefix):
            return num
    return None


def parse_year_file(path) -> pd.Series:
    raw = pd.read_excel(path, header=None)

    # 1) Année hydrologique de départ : cellule du type "1968/1969" ou "1970- 1971"
    start = None
    for v in raw.stack():
        m = YEAR_RE.fullmatch(str(v))
        if m and int(m.group(2)) == int(m.group(1)) + 1:
            start = int(m.group(1))
            break
    if start is None:
        raise ValueError(f"{path}: année hydrologique (ex. 1968/1969) introuvable")

    # 2) En-tête : la cellule « Jour » (n'importe quelle colonne), puis les mois sur la même ligne
    pos = next(((i, j) for i in range(min(len(raw), 40)) for j in range(raw.shape[1])
                if _norm(raw.iat[i, j]) == "jour"), None)
    if pos is None:
        raise ValueError(f"{path}: cellule 'Jour' introuvable")
    header_row, day_col = pos
    col_month = {j: _month_of(raw.iat[header_row, j]) for j in range(raw.shape[1])
                 if j != day_col and _month_of(raw.iat[header_row, j])}
    if len(col_month) != 12:
        raise ValueError(f"{path}: {len(col_month)} mois reconnus au lieu de 12")

    # 3) Une valeur par (jour, mois) ; on ne garde que les dates qui existent vraiment
    out = {}
    for i in range(header_row + 1, header_row + 32):
        day = pd.to_numeric(raw.iat[i, day_col], errors="coerce")
        if pd.isna(day):
            break
        for j, month in col_month.items():
            year = start if month >= 9 else start + 1
            if int(day) > calendar.monthrange(year, month)[1]:
                continue
            cell = raw.iat[i, j]
            if isinstance(cell, str):
                cell = CODES.get(cell.strip().upper(), pd.to_numeric(cell.replace(",", "."), errors="coerce"))
            val = float(cell) if pd.notna(cell) else float("nan")
            out[pd.Timestamp(year, month, int(day))] = val if not val < 0 else float("nan")  # négatif = code « manquant »
    return pd.Series(out).sort_index()