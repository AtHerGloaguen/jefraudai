"""
Re-log le modèle AutoGluon existant vers MLflow LOCAL et l'enregistre avec alias 'prod'.
A exécuter dans le conteneur Jupyter quand le modèle est déjà entraîné.
"""
import os
import sys

os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow:7860"
sys.path.insert(0, "/app/src")

import mlflow
from mlflow.tracking import MlflowClient
from autogluon.tabular import TabularPredictor
from fraud_detection.models.mlflow_tracker import (
    register_model_version,
    set_model_alias,
)

MLFLOW_URI      = "http://mlflow:7860"
EXPERIMENT_NAME = "Fraud_Detection"
MODEL_NAME      = "fraud_detection_model"
AG_MODEL_PATH   = "/app/notebooks/AutogluonModels/ag-20260610_090633"
LOCAL_ROOT      = "file:///mlflow/artifacts"
ALIAS           = "prod"

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient(MLFLOW_URI)

# ── 1. Corriger l'artifact_location de l'expérience ────────────────────────
print(f"[1/5] Connexion MLflow : {MLFLOW_URI}")
exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
if exp is None:
    exp_id = mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=LOCAL_ROOT)
    print(f"[1/5] Expérience créée (id={exp_id}) avec artifact_location={LOCAL_ROOT}")
else:
    exp_id = exp.experiment_id
    current_loc = exp.artifact_location or ""
    if current_loc.startswith("s3://"):
        print(f"[1/5] artifact_location était S3 ({current_loc}) → mise à jour vers local")
        client.update_experiment(exp_id, artifact_location=LOCAL_ROOT)
    else:
        print(f"[1/5] artifact_location OK : {current_loc}")

mlflow.set_experiment(EXPERIMENT_NAME)

# ── 2. Charger AutoGluon ───────────────────────────────────────────────────
print(f"[2/5] Chargement AutoGluon : {AG_MODEL_PATH}")
predictor = TabularPredictor.load(AG_MODEL_PATH)
features = predictor.features()
print(f"[2/5] OK — {len(features)} features : {features[:4]}...")

# ── 3. Nouvelle run avec artefacts locaux ──────────────────────────────────
print("[3/5] Logging run MLflow (artefacts bruts AutoGluon)...")
with mlflow.start_run(run_name="relog-local") as run:
    run_id = run.info.run_id
    print(f"[3/5] artifact_uri du run : {run.info.artifact_uri}")

    mlflow.log_params({"model_type": "autogluon", "ag_path": AG_MODEL_PATH})
    mlflow.log_metrics({
        "accuracy":  0.9985,
        "roc_auc":   0.9956,
        "f1":        0.7782,
        "precision": 0.9256,
        "recall":    0.6714,
    })

    # Log les fichiers AutoGluon bruts dans "model/" — inference_model.py
    # les télécharge et appelle TabularPredictor.load()
    mlflow.log_artifacts(AG_MODEL_PATH, artifact_path="model")
    print("[3/5] Artefacts loggés.")

print(f"[3/5] Run terminée : {run_id}")

# ── 4. Enregistrer dans le Model Registry ─────────────────────────────────
print(f"[4/5] Enregistrement dans le Model Registry ({MODEL_NAME})...")
model_version = register_model_version(MODEL_NAME, run_id, artifact_path="model")
if model_version is None:
    print("ERREUR : enregistrement échoué")
    sys.exit(1)
print(f"[4/5] Version enregistrée : v{model_version.version}")

# ── 5. Alias prod ──────────────────────────────────────────────────────────
print(f"[5/5] Attribution alias '{ALIAS}'...")
set_model_alias(MODEL_NAME, model_version.version, ALIAS)
print(f"[5/5] Alias '{ALIAS}' → {MODEL_NAME} v{model_version.version}")

print("\n✓ Modèle disponible localement. Relancez le consumer avec :")
print("  docker compose restart consumer")
