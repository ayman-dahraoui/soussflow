import json
import sys

import mlflow
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.folds import TARGET, load_features, load_params, split_fold, to_label


def evaluate_fold(df, fold, p):
    train, test, seuil = split_fold(df, fold, p["target"]["quantile"], p["data"]["start"])
    cols = [c for c in df.columns if c != TARGET]
    y_train = to_label(train[TARGET], seuil)
    y_test = to_label(test[TARGET], seuil)

    model = HistGradientBoostingClassifier(**p["train"])
    model.fit(train[cols], y_train)
    proba = model.predict_proba(test[cols])[:, 1]
    pred = (proba >= p["decision"]["threshold"]).astype(int)

    # premiers jours de crue : le debit du jour est encore sous le seuil, mais demain le depasse
    debut = ((test["debit_j0"] <= seuil) & (y_test == 1)).values

    return {
        "seuil": float(seuil),
        "crues": int(y_test.sum()),
        "debuts_crue": int(debut.sum()),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "pr_auc_baseline": float(average_precision_score(y_test, test["debit_j0"])),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "rappel": float(recall_score(y_test, pred, zero_division=0)),
        "rappel_debut": float(pred[debut].mean()) if debut.sum() > 0 else float("nan"),
    }


def main():
    p = load_params()
    df = load_features()
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("soussflow")

    with mlflow.start_run(run_name="walk_forward"):
        mlflow.log_params(p["train"])
        mlflow.log_param("quantile", p["target"]["quantile"])
        mlflow.log_param("features", ",".join(c for c in df.columns if c != TARGET))

        lignes = []
        for i, fold in enumerate(p["validation"]["folds"], start=1):
            with mlflow.start_run(run_name=f"pli_{i}", nested=True):
                mlflow.log_params(fold)
                r = evaluate_fold(df, fold, p)
                mlflow.log_metrics({k: v for k, v in r.items() if not pd.isna(v)})
                lignes.append({"pli": i, **r})

        res = pd.DataFrame(lignes).round(3)
        print(res.to_string(index=False))

        moy_modele = res["pr_auc"].mean()
        moy_base = res["pr_auc_baseline"].mean()
        mlflow.log_metrics({
            "mean_pr_auc": moy_modele,
            "mean_pr_auc_baseline": moy_base,
            "mean_rappel_debut": res["rappel_debut"].mean(),
        })
        print("PR-AUC moyenne : modele", round(moy_modele, 3), "| baseline", round(moy_base, 3))

        metrics = {
            "mean_pr_auc": round(float(moy_modele), 3),
            "mean_pr_auc_baseline": round(float(moy_base), 3),
            "mean_rappel_debut": round(float(res["rappel_debut"].mean()), 3),
        }
        with open("reports/metrics_train.json", "w") as f:
            json.dump(metrics, f, indent=2)

        ok = moy_modele > moy_base
        mlflow.set_tag("quality_gate", "ok" if ok else "echec")
        print("Quality gate :", "OK (le modele bat la baseline)" if ok else "ECHEC (le modele ne bat pas la baseline)")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
