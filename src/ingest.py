"""Etape 7 : assemble les fichiers annuels en une table journaliere."""
from pathlib import Path

import pandas as pd

from src.parse_matrix import parse_year_file

RAW = Path("data/raw")
OUT_DIR = Path("data/processed")


def read_folder(folder):
    """Lit tous les fichiers annuels d'un dossier (= une serie)."""
    parts, report = [], []
    for f in sorted(folder.glob("*.xls*")):
        try:
            s = parse_year_file(f)
        except Exception as e:
            report.append({"serie": folder.name, "fichier": f.name,
                           "statut": "ignore", "detail": str(e)[:100]})
            continue
        parts.append(s)
        report.append({"serie": folder.name, "fichier": f.name, "statut": "ok",
                       "detail": f"{s.index.min().date()} -> {s.index.max().date()}"})
    if not parts:
        return None, report
    allv = pd.concat(parts)
    n_dup = int(allv.index.duplicated().sum())
    daily = allv.groupby(level=0).first().sort_index()
    daily.name = folder.name
    if n_dup:
        report.append({"serie": folder.name, "fichier": "-", "statut": "doublons",
                       "detail": f"{n_dup} jours en double (1re valeur non vide gardee)"})
    return daily, report


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    columns, report = [], []
    for folder in sorted(p for p in RAW.iterdir() if p.is_dir()):
        s, rep = read_folder(folder)
        report += rep
        if s is not None:
            columns.append(s)

    daily = pd.concat(columns, axis=1, sort=True)
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full)
    daily.index.name = "date"
    daily.to_csv(OUT_DIR / "daily.csv")

    rep = pd.DataFrame(report)
    rep.to_csv(OUT_DIR / "ingest_report.csv", index=False)

    print("Statuts :", rep["statut"].value_counts().to_dict())
    print("Fichiers ignores :")
    print(rep[rep["statut"] == "ignore"][["serie", "fichier", "detail"]].to_string(index=False))
    print(f"\nTable : {daily.shape[0]} jours x {daily.shape[1]} colonnes")
    for c in daily.columns:
        v = daily[c].dropna()
        span = daily.loc[v.index.min():v.index.max(), c]
        print(f"{c:20s} {v.index.min().date()} -> {v.index.max().date()}"
              f"  valeurs={len(v)}  manquants={span.isna().mean():.1%}")


if __name__ == "__main__":
    main()