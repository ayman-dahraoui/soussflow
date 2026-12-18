import datetime as dt
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)
MODELE_PRESENT = Path("models/current/model/model.skops").exists()
sans_modele = pytest.mark.skipif(not MODELE_PRESENT, reason="modele non exporte")


def jours(n, pluie, debit):
    debut = dt.date(2024, 7, 1)
    return [
        {
            "date": str(debut + dt.timedelta(days=i)),
            "pluie_tachfine": pluie,
            "debit_ait_melloul": debit,
        }
        for i in range(n)
    ]


def test_trop_peu_de_jours():
    r = client.post("/predict", json={"jours": jours(10, 0.0, 0.0)})
    assert r.status_code == 422


def test_jours_non_consecutifs():
    liste = jours(40, 0.0, 0.0)
    del liste[5]
    r = client.post("/predict", json={"jours": liste})
    assert r.status_code == 422


def test_debit_du_dernier_jour_manquant():
    liste = jours(40, 0.0, 0.0)
    liste[-1]["debit_ait_melloul"] = None
    r = client.post("/predict", json={"jours": liste})
    assert r.status_code == 422


@sans_modele
def test_temps_sec_pas_d_alerte():
    r = client.post("/predict", json={"jours": jours(40, 0.0, 0.0)})
    assert r.status_code == 200
    corps = r.json()
    assert corps["alerte"] is False
    assert corps["probabilite_crue"] < 0.1
    assert corps["jour_prevu"] == "2024-08-10"


@sans_modele
def test_debit_eleve_alerte():
    r = client.post("/predict", json={"jours": jours(40, 20.0, 15.0)})
    assert r.status_code == 200
    assert r.json()["alerte"] is True
