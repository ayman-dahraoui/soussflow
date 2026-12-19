import json

import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.folds import TARGET, load_features, load_params, split_fold, to_label


def main():
    p = load_params()
    df = load_features()
    lignes = []
    for i, fold in enumerate(p["validation"]["folds"], start=1):
        train, test, seuil = split_fold(df, fold, p["target"]["quantile"], p["data"]["start"])
        y = to_label(test[TARGET], seuil)
        score = test["debit_j0"]            # persistance : plus le debit du jour est fort, plus le risque est grand
        pred = (score > seuil).astype(int)  # crue demain si debit du jour > seuil
        lignes.append({
            "pli": i,
            "seuil": round(seuil, 2),
            "jours_test": len(test),
            "crues": int(y.sum()),
            "taux_crue": round(y.mean(), 3),
            "pr_auc": round(average_precision_score(y, score), 3),
            "precision": round(precision_score(y, pred, zero_division=0), 3),
            "rappel": round(recall_score(y, pred, zero_division=0), 3),
        })
    res = pd.DataFrame(lignes)
    print(res.to_string(index=False))
    print("PR-AUC moyenne :", round(res["pr_auc"].mean(), 3))

    metrics = {"mean_pr_auc": round(float(res["pr_auc"].mean()), 3)}
    with open("reports/metrics_baseline.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
