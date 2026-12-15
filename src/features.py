"""Etape 9 : construit les entrees X et le debit de demain a partir de daily.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DAILY = Path("data/processed/daily.csv")
OUT = Path("data/processed/features.csv")


def load_params(path="params.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_features(daily, p):
    """X : uniquement des informations connues au jour t (passe et present)."""
    f = pd.DataFrame(index=daily.index)

    for col in p["features"]["rain_columns"]:
        r = daily[col]
        f[f"{col}_j0"] = r
        for w in p["features"]["rain_windows"]:
            f[f"{col}_cumul{w}"] = r.rolling(w, min_periods=w).sum()

    q = daily[p["target"]["column"]]
    f["debit_j0"] = q
    for k in p["features"]["flow_lags"]:
        f[f"debit_lag{k}"] = q.shift(k)
    f["debit_delta1"] = q - q.shift(1)
    f["debit_max7"] = q.rolling(7, min_periods=7).max()

    jour = daily.index.day_of_year
    f["saison_sin"] = np.sin(2 * np.pi * jour / 365.25)
    f["saison_cos"] = np.cos(2 * np.pi * jour / 365.25)
    return f


def build_next_flow(daily, p):
    """Le debit de demain : la valeur qu'on veut predire (jamais utilisee comme entree)."""
    q = daily[p["target"]["column"]]
    return q.shift(-p["target"]["horizon_days"])


def main():
    p = load_params()
    daily = pd.read_csv(DAILY, index_col="date", parse_dates=True)

    table = build_features(daily, p)
    table["debit_demain"] = build_next_flow(daily, p)

    table = table.loc[p["data"]["start"]:p["data"]["end"]]
    table = table.dropna(subset=["debit_demain"])
    table.to_csv(OUT)

    print(f"Table : {table.shape[0]} jours x {table.shape[1]} colonnes")
    print(f"Periode : {table.index.min().date()} -> {table.index.max().date()}")
    manquants = table.isna().mean().mul(100).round(1)
    print("Colonnes avec valeurs manquantes (%) :")
    print(manquants[manquants > 0].to_string() or "aucune")


if __name__ == "__main__":
    main()