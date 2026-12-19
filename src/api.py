"""Etape 13 : API FastAPI qui sert le modele de crue J+1 (Ait Melloul)."""
import datetime as dt
import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from skops.io import load as skops_load

from src.features import build_features, load_params

DOSSIER = Path(os.environ.get("MODEL_DIR", "models/current"))
TYPES_SKOPS = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]

P = load_params()
MIN_JOURS = max(P["features"]["rain_windows"])  # 30 : la fenetre la plus longue

app = FastAPI(title="SoussFlow - prevision de crue J+1 a Ait Melloul")

# Page de demonstration (servie seulement si le dossier existe)
DEMO_DIR = Path(os.environ.get("DEMO_DIR", "app/demo"))
if DEMO_DIR.is_dir():
    app.mount("/demo", StaticFiles(directory=DEMO_DIR, html=True), name="demo")

    @app.get("/", include_in_schema=False)
    def accueil():
        return RedirectResponse("/demo/")


class Jour(BaseModel):
    date: dt.date
    pluie_tachfine: float | None = Field(None, ge=0, description="Pluie du jour a Tachfine (mm)")
    debit_ait_melloul: float | None = Field(None, ge=0, description="Debit du jour a Ait Melloul (m3/s)")


class Requete(BaseModel):
    jours: list[Jour] = Field(min_length=MIN_JOURS)


class Reponse(BaseModel):
    dernier_jour: dt.date
    jour_prevu: dt.date
    probabilite_crue: float
    alerte: bool
    seuil_decision: float
    seuil_crue_m3s: float


@lru_cache(maxsize=1)
def charger():
    meta = json.loads((DOSSIER / "model_meta.json").read_text(encoding="utf-8"))
    modele = skops_load(DOSSIER / "model" / "model.skops", trusted=TYPES_SKOPS)
    return modele, meta


@app.get("/health")
def health():
    _, meta = charger()
    return {
        "statut": "ok",
        "seuil_decision": meta["seuil_decision"],
        "seuil_crue_m3s": meta["seuil_crue"],
        "horizon_jours": meta["horizon_jours"],
    }


@app.post("/predict", response_model=Reponse)
def predict(req: Requete):
    daily = pd.DataFrame([j.model_dump() for j in req.jours])
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").set_index("date").astype(float)

    ecarts = daily.index.to_series().diff().dropna()
    if not (ecarts == pd.Timedelta(days=1)).all():
        raise HTTPException(422, "Les jours doivent etre consecutifs : un par jour, sans trou ni doublon.")
    if pd.isna(daily["debit_ait_melloul"].iloc[-1]):
        raise HTTPException(422, "Le debit du dernier jour est obligatoire.")

    modele, meta = charger()
    feats = build_features(daily, P)
    X = feats[meta["features"]].iloc[[-1]]
    proba = float(modele.predict_proba(X)[0, 1])

    dernier = daily.index[-1].date()
    return Reponse(
        dernier_jour=dernier,
        jour_prevu=dernier + dt.timedelta(days=meta["horizon_jours"]),
        probabilite_crue=round(proba, 4),
        alerte=proba >= meta["seuil_decision"],
        seuil_decision=meta["seuil_decision"],
        seuil_crue_m3s=round(meta["seuil_crue"], 3),
    )
