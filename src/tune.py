import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, fbeta_score, precision_score, recall_score

from src.folds import TARGET, load_features, load_params, split_fold, to_label

GRILLE = np.round(np.arange(0.05, 0.96, 0.05), 2)
CONFIGS = ["balanced", None]


def probas_par_pli(df, p, class_weight):
    cols = [c for c in df.columns if c != TARGET]
    sorties = []
    for fold in p["validation"]["folds"]:
        train, test, seuil = split_fold(df, fold, p["target"]["quantile"], p["data"]["start"])
        model = HistGradientBoostingClassifier(**{**p["train"], "class_weight": class_weight})
        model.fit(train[cols], to_label(train[TARGET], seuil))
        proba = model.predict_proba(test[cols])[:, 1]
        y = to_label(test[TARGET], seuil).values
        debut = ((test["debit_j0"] <= seuil).values) & (y == 1)
        sorties.append((y, proba, debut))
    return sorties


def table_seuils(sorties):
    lignes = []
    for s in GRILLE:
        prec, rap, f2, rdeb = [], [], [], []
        for y, proba, debut in sorties:
            pred = (proba >= s).astype(int)
            prec.append(precision_score(y, pred, zero_division=0))
            rap.append(recall_score(y, pred, zero_division=0))
            f2.append(fbeta_score(y, pred, beta=2, zero_division=0))
            rdeb.append(pred[debut].mean() if debut.sum() > 0 else np.nan)
        lignes.append({
            "seuil_decision": s,
            "precision": np.mean(prec),
            "rappel": np.mean(rap),
            "f2": np.mean(f2),
            "rappel_debut": np.nanmean(rdeb),
        })
    return pd.DataFrame(lignes)


def main():
    p = load_params()
    df = load_features()
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("soussflow")

    for cw in CONFIGS:
        sorties = probas_par_pli(df, p, cw)
        tab = table_seuils(sorties)
        pr_auc = float(np.mean([average_precision_score(y, proba) for y, proba, _ in sorties]))
        best = tab.loc[tab["f2"].idxmax()]

        with mlflow.start_run(run_name="tuning_class_weight_" + str(cw)):
            mlflow.log_param("class_weight", str(cw))
            mlflow.log_metrics({
                "mean_pr_auc": pr_auc,
                "best_seuil_decision": float(best["seuil_decision"]),
                "best_f2": float(best["f2"]),
                "best_precision": float(best["precision"]),
                "best_rappel": float(best["rappel"]),
                "best_rappel_debut": float(best["rappel_debut"]),
            })
            mlflow.log_text(tab.round(3).to_csv(index=False), "table_seuils.csv")

        print("=== class_weight =", cw, "| PR-AUC moyenne :", round(pr_auc, 3))
        print(tab.round(3).to_string(index=False))
        print(">>> meilleur seuil (F2) :", float(best["seuil_decision"]), "\n")


if __name__ == "__main__":
    main()
