from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app

DEMO = Path("app/demo")

pytestmark = pytest.mark.skipif(
    not (DEMO / "index.html").exists(), reason="page de demonstration absente"
)

client = TestClient(app)


def test_page_demo_servie():
    r = client.get("/demo/")
    assert r.status_code == 200
    assert "SoussFlow" in r.text


def test_accueil_redirige_vers_la_demo():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"].endswith("/demo/")


def test_donnees_demo_valides():
    r = client.get("/demo/data.json")
    assert r.status_code == 200
    d = r.json()
    assert len(d["pluie"]) == len(d["debit"])
    assert d["debut"] == "2018-07-01"
    assert d["seuil_crue"] > 0
