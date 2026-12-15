"""Exploration du debit d'Ait Melloul : choisir le seuil de crue."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DAILY = Path("data/processed/daily.csv")
OUT = Path("reports")


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DAILY, index_col="date", parse_dates=True)
    q = df["debit_ait_melloul"].dropna()

    print("== Debit Ait Melloul (m3/s) ==")
    print(q.describe(percentiles=[.5, .9, .95, .99]).round(2).to_string())
    p95 = q.quantile(0.95)
    print(f"\nSeuil P95 = {p95:.2f} m3/s ; jours au-dessus : {(q > p95).sum()} sur {len(q)}")
    print(f"Jours a debit quasi nul (< 0.01) : {(q < 0.01).mean():.1%}")

    print("\n10 plus gros debits :")
    print(q.nlargest(10).round(1).to_string())

    par_annee = (q > p95).groupby(q.index.year).sum()
    print("\nJours > P95 par annee (5 annees les plus riches) :")
    print(par_annee.nlargest(5).to_string())

    fig, ax = plt.subplots(figsize=(12, 4))
    q.plot(ax=ax, lw=0.5)
    ax.axhline(p95, color="red", ls="--", label=f"P95 = {p95:.1f}")
    ax.set_ylabel("m3/s")
    ax.set_title("Debit moyen journalier, Ait Melloul")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "debit_ait_melloul.png", dpi=120)
    print("\nGraphique : reports/debit_ait_melloul.png")


if __name__ == "__main__":
    main()