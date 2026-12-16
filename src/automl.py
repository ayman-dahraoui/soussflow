import warnings

import mlflow
import pandas as pd
from flaml import AutoML
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from src.folds import TARGET, load_features, load_params, split_fold, to_label

ESTIMATEURS = ["lgbm", "xgboost", "rf", "extra_tree"]

warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")


def main():
    p = load_params()
    df = load_features()
    cols = [c for c in df.columns if c != TARGET]
    budget = p["automl"]["time_budget"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("soussflow")

    lignes = []
    with mlflow.start_run(run_name="automl_walk_forward"):
        mlflow.log_param("time_budget_s", budget)
        mlflow.log_param("estimateurs", ",".join(ESTIMATEURS))
        mlflow.log_param("validation_interne", "cv chronologique (3 coupures)")

        for i, fold in enumerate(p["validation"]["folds"], start=1):
            train, test, seuil = split_fold(df, fold, p["target"]["quantile"], p["data"]["start"])
            y_train = to_label(train[TARGET], seuil)
            y_test = to_label(test[TARGET], seuil)

            hgb = HistGradientBoostingClassifier(**p["train"]).fit(train[cols], y_train)
            pr_hgb = average_precision_score(y_test, hgb.predict_proba(test[cols])[:, 1])

            automl = AutoML()
            automl.fit(
                X_train=train[cols],
                y_train=y_train,
                task="classification",
                metric="ap",
                time_budget=budget,
                estimator_list=ESTIMATEURS,
                eval_method="cv",
                n_splits=3,
                split_type="time",
                seed=42,
                verbose=0,
                mlflow_logging=False,
            )
            pr_auto = average_precision_score(y_test, automl.predict_proba(test[cols])[:, 1])

            with mlflow.start_run(run_name="pli_" + str(i), nested=True):
                mlflow.log_param("meilleur_modele", automl.best_estimator)
                mlflow.log_param("meilleure_config", str(automl.best_config))
                mlflow.log_metrics({"pr_auc_automl": pr_auto, "pr_auc_hgb_manuel": pr_hgb})

            lignes.append({
                "pli": i,
                "pr_auc_hgb_manuel": pr_hgb,
                "pr_auc_automl": pr_auto,
                "meilleur_modele": automl.best_estimator,
            })

        res = pd.DataFrame(lignes)
        moy_hgb = res["pr_auc_hgb_manuel"].mean()
        moy_auto = res["pr_auc_automl"].mean()
        mlflow.log_metrics({"mean_pr_auc_hgb_manuel": moy_hgb, "mean_pr_auc_automl": moy_auto})

        print(res.round(3).to_string(index=False))
        print("PR-AUC moyenne : manuel", round(moy_hgb, 3), "| AutoML", round(moy_auto, 3))


if __name__ == "__main__":
    main()
