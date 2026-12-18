import pathlib
import shutil

import mlflow
from mlflow import MlflowClient

NOM_MODELE = "soussflow-crue-j1"
ALIAS = "candidate"
DEST = pathlib.Path("models/current")


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    mv = client.get_model_version_by_alias(NOM_MODELE, ALIAS)

    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)

    mlflow.artifacts.download_artifacts(
        artifact_uri="models:/" + NOM_MODELE + "@" + ALIAS, dst_path=str(DEST / "model")
    )
    mlflow.artifacts.download_artifacts(
        artifact_uri="runs:/" + mv.run_id + "/model_meta.json", dst_path=str(DEST)
    )

    print("Modele", NOM_MODELE, "version", mv.version, "alias", ALIAS)
    for f in sorted(DEST.rglob("*")):
        if f.is_file():
            print(" ", f.as_posix(), f.stat().st_size, "octets")


if __name__ == "__main__":
    main()
