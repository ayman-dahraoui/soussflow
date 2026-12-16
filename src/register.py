import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.folds import TARGET, load_features, load_params, to_label

NOM_MODELE = "soussflow-crue-j1"
SEUIL_DECISION = load_params()["decision"]["threshold"]
TYPES_SKOPS = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def main():
    p = load_params()
    df = load_features()
    cols = [c for c in df.columns if c != TARGET]

    # train final : tout ce qui precede la periode de test final (on retire 2 jours : purge de la cible)
    ft = p["validation"]["final_test"]
    fin_train = pd.Timestamp(ft["start"]) - pd.Timedelta(days=2)
    train = df.loc[pd.Timestamp(p["data"]["start"]):fin_train]
    test = df.loc[ft["start"]:ft["end"]]

    seuil = float(train["debit_j0"].quantile(p["target"]["quantile"]))
    y_train = to_label(train[TARGET], seuil)
    y_test = to_label(test[TARGET], seuil)

    model = HistGradientBoostingClassifier(**p["train"])
    model.fit(train[cols], y_train)
    proba = model.predict_proba(test[cols])[:, 1]
    pred = (proba >= SEUIL_DECISION).astype(int)
    debut = ((test["debit_j0"] <= seuil) & (y_test == 1)).values

    metriques = {
        "pr_auc": float(average_precision_score(y_test, proba)),
        "pr_auc_baseline": float(average_precision_score(y_test, test["debit_j0"].fillna(0))),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "rappel": float(recall_score(y_test, pred, zero_division=0)),
        "crues_test": int(y_test.sum()),
        "debuts_crue_test": int(debut.sum()),
    }
    if debut.sum() > 0:
        metriques["rappel_debut"] = float(pred[debut].mean())
    ok = metriques["pr_auc"] > metriques["pr_auc_baseline"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("soussflow")
    with mlflow.start_run(run_name="modele_final"):
        mlflow.log_params(p["train"])
        mlflow.log_param("seuil_crue", round(seuil, 3))
        mlflow.log_param("train_debut", str(train.index.min().date()))
        mlflow.log_param("train_fin", str(train.index.max().date()))
        mlflow.log_metrics(metriques)
        mlflow.log_dict(
            {
                "seuil_crue": seuil,
                "seuil_decision": SEUIL_DECISION,
                "features": cols,
                "horizon_jours": p["target"]["horizon_days"],
            },
            "model_meta.json",
        )
        signature = infer_signature(train[cols], model.predict_proba(train[cols])[:, 1])
        info = mlflow.sklearn.log_model(
            model, name="model", signature=signature, registered_model_name=NOM_MODELE,
            skops_trusted_types=TYPES_SKOPS
        )

    client = MlflowClient()
    version = info.registered_model_version
    client.set_registered_model_alias(NOM_MODELE, "candidate", version)
    if ok:
        client.set_registered_model_alias(NOM_MODELE, "champion", version)

    print("Seuil de crue (P95 du train final) :", round(seuil, 2), "m3/s")
    print({k: round(v, 3) for k, v in metriques.items()})
    print("Version enregistree :", version)
    print("Alias champion :", "OUI (le modele bat la baseline)" if ok else "NON (le modele ne bat pas la baseline)")


if __name__ == "__main__":
    main()
