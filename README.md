# SoussFlow : prévision de crue à J+1 à Aït Melloul (Souss-Massa)

[![CI](https://github.com/ayman-dahraoui/soussflow/actions/workflows/ci.yml/badge.svg)](https://github.com/ayman-dahraoui/soussflow/actions/workflows/ci.yml)

Projet MLOps du module « Déploiement d'applications intelligentes » (EMSI, 5IADATA).
Question posée : à partir de la pluie et du débit des jours précédents, le débit à la station d'Aït Melloul dépassera-t-il **demain** un seuil de crue ?

## Données

- Séries journalières de pluie et de débit de l'Agence du Bassin Hydraulique de Souss-Massa (ABHSMD), publiées sur [data.gov.ma](https://data.gov.ma) (licence ODbL).
- Période d'étude : 1976-09-01 → 2024-08-31.
- Cible : `Y(t) = 1` si le débit au jour `t+1` dépasse un seuil `S`, égal au percentile 95 du débit sur la fenêtre d'entraînement (3,90 m³/s pour le modèle final). **Cette définition de la crue est propre au projet, ce n'est pas un seuil officiel.**

## Résultats

Validation walk-forward sur 4 plis (le modèle n'est jamais testé sur le passé de son entraînement), puis un test final jamais utilisé pour régler le modèle (2018-09-01 → 2024-08-31, 13 jours de crue). Métrique principale : PR-AUC (l'exactitude est inutile ici : prédire « pas de crue » tout le temps donne 92 à 99 %).

| | PR-AUC |
|---|---|
| Baseline de persistance (moyenne des 4 plis) | 0,702 |
| Modèle de gradient boosting (moyenne des 4 plis) | 0,774 |
| AutoML FLAML (moyenne des 4 plis) | 0,766 |
| Test final 2018-2024 : baseline | 0,661 |
| Test final 2018-2024 : modèle | 0,659 |

Sur le test final, le modèle égale la baseline sans la dépasser : il n'a donc pas passé le « quality gate » et n'est enregistré que sous l'alias `candidate`, pas `champion`. Il détecte 11 crues sur 13, avec une précision de 27 % (seuil de décision de 0,10, choisi sur les plis de validation). Ce résultat est conservé tel quel, sans réglage sur le test final. Détails dans la [Model Card](docs/model_card.md).

## Pipeline

1. **Ingestion** : téléchargement des fichiers annuels, lecture des matrices Excel, assemblage dans `data/processed/daily.csv`.
2. **Variables** : pluie cumulée (3, 7, 14, 30 jours), débit du jour, retards, variation, saison. Un test automatique vérifie qu'aucune variable ne regarde le futur.
3. **Baseline** : règle de persistance (le score à battre).
4. **Entraînement** : `HistGradientBoostingClassifier`, suivi dans MLflow, avec un quality gate contre la baseline.
5. **Registre** : modèle final versionné dans le Model Registry MLflow. Cette étape reste volontaire (hors du pipeline DVC) : promouvoir un modèle est une décision, pas un automatisme.
6. **Explicabilité** : valeurs SHAP et [Model Card](docs/model_card.md).
7. **API** : FastAPI, qui recalcule les variables avec le même code qu'à l'entraînement.
8. **Docker** : image qui contient l'API, ses dépendances aux versions exactes et le modèle.
9. **Kubernetes** : déploiement de l'image en 2 réplicas avec contrôles de santé.
10. **CI** : tests lancés automatiquement par GitHub Actions à chaque Pull Request.

Les étapes 1 à 4 forment le pipeline DVC (`dvc.yaml`) : `dvc repro` ne rejoue que ce qui a changé (données, code ou paramètres).

Outils : DVC, MLflow, FLAML, SHAP, FastAPI, Docker, Kubernetes, GitHub Actions, GitHub (une branche par tâche, Pull Request relue par un collègue avant fusion dans `main`).

Expériences non retenues, documentées : le débit de Talaint en amont ([docs/experiences.md](docs/experiences.md)) et l'AutoML ([docs/automl.md](docs/automl.md)).

## Structure du dépôt

```
src/                  code : ingestion, variables, baseline, entraînement, registre, SHAP, API
tests/                tests (variables sans fuite du futur, API)
docs/                 Model Card, notes sur les données, expériences, AutoML
reports/              figures SHAP et métriques JSON suivies par DVC
k8s/                  manifestes Kubernetes (Deployment, Service)
scripts/              script d'appel de l'API
.github/workflows/    intégration continue
dvc.yaml, params.yaml pipeline DVC et paramètres
Dockerfile            image de l'API (dépendances : requirements-api.txt)
```

## Reproduire le projet

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.download          # télécharge les données brutes
dvc repro                       # ingestion, variables, baseline, entraînement (quality gate)
dvc metrics show                # PR-AUC de la baseline et du modèle
python -m src.register          # enregistre le modèle final dans le registre MLflow
python -m src.explain           # SHAP
python -m pytest -v             # tests
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Les paramètres (période, seuil, variables, hyperparamètres) sont dans `params.yaml`.

## Utiliser l'API

```powershell
python -m src.export_model                  # copie le modèle dans models/current
python -m uvicorn src.api:app --port 8000
```

`POST /predict` attend au moins 30 jours consécutifs de pluie (Tachfine) et de débit (Aït Melloul), le débit du dernier jour étant obligatoire :

```json
{
  "jours": [
    {"date": "2024-07-01", "pluie_tachfine": 0.0, "debit_ait_melloul": 0.0}
  ]
}
```

Réponse : probabilité de crue demain, alerte (probabilité ≥ 0,10) et seuil de crue. Documentation interactive sur `/docs`.

## Docker

```powershell
python -m src.export_model
docker build -t soussflow-api:1.0 .
docker run --rm -p 127.0.0.1:8000:8000 soussflow-api:1.0
python scripts\appel_api.py
```

## Kubernetes

Testé sur le cluster local de Docker Desktop (kubeadm). L'image est construite en local : `imagePullPolicy: IfNotPresent`.

```powershell
kubectl apply -f k8s/
kubectl rollout status deployment/soussflow-api
kubectl port-forward service/soussflow-api 8000:8000
python scripts\appel_api.py
```

- `k8s/deployment.yaml` : 2 réplicas ; contrôle de disponibilité et contrôle de vie sur `/health` (un pod ne reçoit du trafic que lorsque le modèle est chargé, et un conteneur qui ne répond plus est redémarré) ; ressources demandées et limite mémoire.
- `k8s/service.yaml` : Service interne qui répartit les requêtes entre les pods. L'API n'est pas exposée hors du cluster.

## Intégration continue

GitHub Actions (`.github/workflows/ci.yml`) lance `python -m pytest` à chaque Pull Request et à chaque fusion dans `main`, sur une machine Linux neuve avec Python 3.13 et les versions de `requirements-api.txt` (les mêmes que dans l'image Docker). La branche `main` est protégée : une PR doit être approuvée par un relecteur avant fusion.

## Limites

- Environ 80 % des jours ont un débit nul, et les crues sont très inégales selon les années (88 jours en 1988-89, 0 à 7 par an depuis 2012) : le comportement du bassin change, ce qui fragilise un modèle entraîné sur le passé.
- Le test final ne compte que 13 jours de crue : les résultats sont à lire avec prudence.
- Les données et le registre MLflow sont locaux (pas de stockage distant DVC). Le modèle n'est pas versionné dans Git : la CI ignore donc les 2 tests de comportement de l'API et ne construit pas l'image Docker.
- Un modèle explicable n'est pas un modèle causal : les valeurs SHAP décrivent le comportement du modèle, pas des relations de cause à effet.

## Licence des données

Données de l'ABHSMD, licence ODbL.