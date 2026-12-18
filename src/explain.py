import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier

from src.folds import TARGET, load_features, load_params, to_label

N_FOND = 50
N_CRUES = 200
N_HASARD = 200


def main():
    p = load_params()
    df = load_features()
    cols = [c for c in df.columns if c != TARGET]

    # meme modele que register.py : train final jusqu'a la veille-purge du test final
    ft = p["validation"]["final_test"]
    train = df.loc[pd.Timestamp(p["data"]["start"]):pd.Timestamp(ft["start"]) - pd.Timedelta(days=2)]
    seuil = float(train["debit_j0"].quantile(p["target"]["quantile"]))
    y_train = to_label(train[TARGET], seuil)
    model = HistGradientBoostingClassifier(**p["train"]).fit(train[cols], y_train)

    def proba(x):
        return model.predict_proba(pd.DataFrame(x, columns=cols))[:, 1]

    fond = train[cols].sample(N_FOND, random_state=0)
    crues = train[cols][y_train == 1].sample(N_CRUES, random_state=0)
    hasard = train[cols].sample(N_HASARD, random_state=1)
    x = pd.concat([crues, hasard])

    sv = shap.Explainer(proba, fond, seed=0)(x)

    out = pathlib.Path("reports")
    out.mkdir(exist_ok=True)
    shap.plots.beeswarm(sv, max_display=len(cols), show=False)
    plt.tight_layout()
    plt.savefig(out / "shap_beeswarm.png", dpi=150)
    plt.close()
    shap.plots.bar(sv, max_display=len(cols), show=False)
    plt.tight_layout()
    plt.savefig(out / "shap_importance.png", dpi=150)
    plt.close()

    imp = pd.Series(np.abs(sv.values).mean(axis=0), index=cols).sort_values(ascending=False)
    imp.round(4).to_csv(out / "shap_importance.csv", header=["mean_abs_shap"])
    print(imp.round(4).to_string())

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("soussflow")
    with mlflow.start_run(run_name="explicabilite"):
        mlflow.log_param("echantillon", str(N_CRUES) + " jours de crue + " + str(N_HASARD) + " au hasard (train final)")
        for f in ["shap_beeswarm.png", "shap_importance.png", "shap_importance.csv"]:
            mlflow.log_artifact(str(out / f))


if __name__ == "__main__":
    main()
