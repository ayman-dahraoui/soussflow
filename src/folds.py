import pandas as pd
import yaml

TARGET = "debit_demain"


def load_params(path="params.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_features(path="data/processed/features.csv"):
    return pd.read_csv(path, index_col=0, parse_dates=True)


def split_fold(df, fold, quantile, start):
    """Decoupe un pli. Renvoie train, test et le seuil de crue S (calcule sur le train seul)."""
    debut = pd.Timestamp(start)
    # on retire le dernier jour du train : sa cible (le lendemain) tombe dans la periode de test
    fin_train = pd.Timestamp(fold["train_end"]) - pd.Timedelta(days=1)
    train = df.loc[debut:fin_train]
    test = df.loc[fold["test_start"]:fold["test_end"]]
    seuil = train["debit_j0"].quantile(quantile)
    return train, test, seuil


def to_label(series, seuil):
    """1 si le debit depasse le seuil (crue), 0 sinon."""
    return (series > seuil).astype(int)
