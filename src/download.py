"""Étape 6 – Téléchargement des fichiers annuels depuis data.gov.ma (API CKAN).

    python -m src.download --dry-run    # liste ce qui serait téléchargé, sans rien télécharger
    python -m src.download              # télécharge dans data/raw/<serie>/ (les fichiers déjà là sont ignorés)
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

API = "https://data.gov.ma/data/api/3/action/package_show"
RAW = Path("data/raw")
HEADERS = {"User-Agent": "soussflow-projet-etudiant/1.0"}

# dossier local -> identifiant du jeu de données sur data.gov.ma
SERIES = {
    "pluie_tachfine": "pluie-journaliere-du-barrage-y-b-tachfine-1967-2024",
    "pluie_abhsmd": "pluie-journaliere-de-la-station-abhsmd-ex-drh-agadir-1986-2024",
    "pluie_talaint": "pluie-journaliere-de-la-station-talaint-2007-2024",
    "pluie_ait_melloul": "pluie-journaliere-de-la-station-ait-melloul-2011-2024",
    "debit_talaint": "debit-moyen-journalier-de-la-station-talaint-1993-2024",
    "debit_ait_melloul": "debit-moyen-journalier-de-la-station-ait-melloul-1970-2024",
}


def is_excel(res: dict) -> bool:
    fmt = str(res.get("format") or "").upper()
    return fmt in {"XLSX", "XLS"} or str(res.get("url", "")).lower().endswith((".xlsx", ".xls"))


def list_resources(slug: str) -> list[dict]:
    """Interroge l'API CKAN et renvoie les fichiers Excel du jeu de données."""
    r = requests.get(API, params={"id": slug}, headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()
    if not data.get("success"):
        raise RuntimeError(f"{slug}: l'API a répondu success=false")
    return [res for res in data["result"]["resources"] if is_excel(res)]


def file_name(res: dict, used: set[str]) -> str:
    name = unquote(Path(urlparse(res["url"]).path).name)
    if not name.lower().endswith((".xlsx", ".xls")):
        name = f"{res['id']}.xlsx"
    if name in used:                       # deux fichiers de même nom : on préfixe par l'identifiant
        name = f"{res['id'][:8]}_{name}"
    used.add(name)
    return name


def download(url: str, dest: Path, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def main(dry_run: bool = False) -> None:
    manifest = []
    for folder, slug in SERIES.items():
        resources = list_resources(slug)
        used: set[str] = set()
        print(f"\n{folder}: {len(resources)} fichiers Excel")
        for k, res in enumerate(resources):
            name = file_name(res, used)
            dest = RAW / folder / name
            manifest.append({"serie": folder, "fichier": name, "resource_id": res["id"], "url": res["url"]})
            if dry_run:
                if k < 3:
                    print(f"   {name}\n      {res['url']}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                continue
            download(res["url"], dest)
            time.sleep(0.3)                # on ménage le serveur
        if not dry_run:
            n = len(list((RAW / folder).glob("*.xls*")))
            print(f"   -> {n} fichiers dans {RAW / folder}")
    if not dry_run:
        with open(RAW / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["serie", "fichier", "resource_id", "url"])
            w.writeheader()
            w.writerows(manifest)
        print(f"\nmanifest : {RAW / 'manifest.csv'} ({len(manifest)} lignes)")


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)