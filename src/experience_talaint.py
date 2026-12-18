import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.folds import TARGET, load_features, load_params, split_fold, to_label

DEBUT_TALAINT = "1993-09-01"


def talaint_features():
    daily = pd.read_csv("data/processed/daily.csv", index_col="date", parse_dates=True)
    u = daily["debit_talaint"]
    return pd.DataFrame({
        "talaint_j0": u,
        "talaint_delta1": u - u.shift(1),
        "talaint_max3": u.rolling(3, min_periods=3).max(),
    })


def run_variant(df, p, cols):
    lignes = []
    for i, fold in enumerate(p["validation"]["folds"][1:], start=2):
        train, test, seuil = split_fold(df, fold, p["target"]["quantile"], DEBUT_TALAINT)
        model = HistGradientBoostingClassifier(**p["train"])
        model.fit(train[cols], to_label(train[TARGET], seuil))
        proba = model.predict_proba(test[cols])[:, 1]
        y = to_label(test[TARGET], seuil).values
        pred = (proba >= p["decision"]["threshold"]).astype(int)
        debut = ((test["debit_j0"] <= seuil).values) & (y == 1)
        lignes.append({
            "pli": i,
            "pr_auc": average_precision_score(y, proba),
            "pr_auc_baseline": average_precision_score(y, test["debit_j0"].fillna(0)),
            "precision": precision_score(y, pred, zero_division=0),
            "rappel": recall_score(y, pred, zero_division=0),
            "rappel_debut": pred[debut].mean() if debut.sum() > 0 else np.nan,
        })
    return pd.DataFrame(lignes)


def main():
    p = load_params()
    df = load_features().join(talaint_features())
    base = [c for c in df.columns if c != TARGET and not c.startswith("talaint")]
    toutes = [c for c in df.columns if c != TARGET]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("soussflow")

    for nom, cols in [("sans_talaint", base), ("avec_talaint", toutes)]:
        res = run_variant(df, p, cols)
        moy = res.drop(columns="pli").mean()
        with mlflow.start_run(run_name="experience_" + nom):
            mlflow.log_param("variante", nom)
            mlflow.log_param("features", ",".join(cols))
            mlflow.log_param("train_debut", DEBUT_TALAINT)
            mlflow.log_param("plis", "2,3,4")
            mlflow.log_metrics({"mean_" + k: float(v) for k, v in moy.items() if not pd.isna(v)})
        print("=== " + nom + " (" + str(len(cols)) + " features) ===")
        print(res.round(3).to_string(index=False))
        print("MOYENNE :", moy.round(3).to_dict(), "\n")


if __name__ == "__main__":
    main()
