"""
Pipeline de réentraînement automatique.

Compare les prédictions stockées en base avec les labels réels,
entraîne un nouveau modèle sur les données récentes et le promeut
en production si ses performances sont meilleures.

Usage :
    python -m fraud_detection.pipelines.retraining_pipeline \
        --data-path data/raw/transactions.csv

Ou depuis un orchestrateur :
    from fraud_detection.pipelines.retraining_pipeline import RetrainingPipeline
    pipeline = RetrainingPipeline()
    pipeline.run(data_path="data/raw/transactions.csv")
"""
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


class RetrainingPipeline:
    """
    Orchestre le réentraînement du modèle de détection de fraude.

    Étapes :
        1. Chargement des nouvelles données (CSV ou PostgreSQL)
        2. Validation de la qualité des données
        3. Transformation + préparation
        4. Entraînement AutoGluon
        5. Évaluation et comparaison avec le modèle en production
        6. Promotion automatique si amélioration
        7. Logging MLflow complet
    """

    def __init__(self, config_path=None, model_name=None):
        from fraud_detection.configuration import get_mlflow_config, load_config

        self.config = load_config(config_path)
        mlflow_conf = get_mlflow_config(self.config)

        self.model_name = model_name or mlflow_conf.get("model_name", "fraud_detection_model")
        self.tracking_uri = mlflow_conf.get("tracking_uri")
        self.experiment_name = mlflow_conf.get("experiment_name", "Fraud_Detection")
        self.prod_alias = mlflow_conf.get("prod_alias", "prod")

        self.data = None
        self.model = None
        self.metrics: dict = {}
        self.run_id: str | None = None

    # ------------------------------------------------------------------
    # Étapes
    # ------------------------------------------------------------------

    def step_load_data(self, data_path: str) -> bool:
        from fraud_detection.data.data_loader import load_data

        logger.info("=== ETAPE 1 : CHARGEMENT DES DONNEES ===")
        self.data = load_data(data_path)
        if self.data is None or self.data.empty:
            logger.error("Donnees vides ou introuvables : %s", data_path)
            return False
        logger.info("Donnees chargees : %s", self.data.shape)
        return True

    def step_load_from_postgres(self, db_uri: str, days: int = 30) -> bool:
        """Charge les transactions avec label réel depuis PostgreSQL."""
        logger.info("=== ETAPE 1 : CHARGEMENT DEPUIS POSTGRESQL (derniers %d jours) ===", days)
        try:
            from sqlalchemy import create_engine, text
            import pandas as pd

            engine = create_engine(db_uri)
            query = text("""
                SELECT *
                FROM predictions
                WHERE is_fraud_true >= 0
                  AND predicted_at >= NOW() - INTERVAL ':days days'
                ORDER BY predicted_at DESC
            """)
            with engine.connect() as conn:
                self.data = pd.read_sql(query, conn, params={"days": days})

            if self.data.empty:
                logger.warning("Aucune donnee labellisee trouvee sur les %d derniers jours", days)
                return False

            logger.info("Donnees chargees depuis PostgreSQL : %s", self.data.shape)
            return True
        except Exception as exc:
            logger.error("Erreur chargement PostgreSQL : %s", exc)
            return False

    def step_transform_data(self) -> bool:
        logger.info("=== ETAPE 2 : TRANSFORMATION DES DONNEES ===")
        from fraud_detection.data.data_transformer import clean_data

        drop_cols = self.config.get("data", {}).get("drop_columns", [])
        try:
            self.data = clean_data(self.data, columns_to_drop=drop_cols)
            logger.info("Donnees nettoyees : %s colonnes", len(self.data.columns))
            return True
        except Exception as exc:
            logger.error("Erreur transformation : %s", exc)
            return False

    def step_prepare_data(self) -> bool:
        logger.info("=== ETAPE 3 : PREPARATION DES DONNEES ===")
        from fraud_detection.data.data_preparation import prepare_data, split_data

        target = self.config.get("data", {}).get("target_column", "is_fraud")
        test_size = self.config.get("model", {}).get("test_size", 0.2)
        random_state = self.config.get("model", {}).get("random_state", 42)

        try:
            self.X_train, self.X_test, self.y_train, self.y_test = split_data(
                self.data, test_size=test_size, random_state=random_state, target_column=target,
            )
            result = prepare_data(self.X_train, self.X_test, autogluon=True)
            self.X_train = result["X_train"]
            self.X_test = result["X_test"]
            logger.info("Train=%s  Test=%s", self.X_train.shape, self.X_test.shape)
            return True
        except Exception as exc:
            logger.error("Erreur preparation : %s", exc)
            return False

    def step_train(self) -> bool:
        logger.info("=== ETAPE 4 : ENTRAINEMENT AutoGluon ===")
        from fraud_detection.models.autogluon_model import AutoGluonModel

        try:
            self.model = AutoGluonModel(presets="good").fit(self.X_train, self.y_train)
            logger.info("Modele entraine : %s", self.model)
            return True
        except Exception as exc:
            logger.error("Erreur entrainement : %s", exc)
            return False

    def step_evaluate(self) -> bool:
        logger.info("=== ETAPE 5 : EVALUATION ===")
        try:
            self.metrics = self.model.evaluate(self.X_test, self.y_test)
            logger.info(
                "accuracy=%.3f  precision=%.3f  recall=%.3f  f1=%.3f",
                self.metrics.get("accuracy", 0),
                self.metrics.get("precision", 0),
                self.metrics.get("recall", 0),
                self.metrics.get("f1", 0),
            )
            return True
        except Exception as exc:
            logger.error("Erreur evaluation : %s", exc)
            return False

    def step_log_mlflow(self) -> bool:
        logger.info("=== ETAPE 6 : LOGGING MLFLOW ===")
        import mlflow
        from fraud_detection.models.mlflow_tracker import (
            end_mlflow_run,
            log_metrics,
            log_model,
            log_params,
            promote_model_to_production,
            register_model_version,
            set_mlflow_tracking,
            start_mlflow_run,
        )

        try:
            set_mlflow_tracking(self.tracking_uri)
            run_name = f"retrain_{datetime.now(tz=timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            start_mlflow_run(self.experiment_name, run_name=run_name)

            log_params({
                "model_type": "auto_gluon",
                "presets": "good",
                "train_size": len(self.X_train),
                "test_size": len(self.X_test),
            })
            # Garder uniquement les métriques numériques pour MLflow
            numeric_metrics = {k: float(v) for k, v in self.metrics.items() if isinstance(v, (int, float))}
            log_metrics(numeric_metrics)
            log_model(self.model.predictor, artifact_path="model")

            self.run_id = mlflow.active_run().info.run_id
            end_mlflow_run()

            # Enregistrement dans le Model Registry
            model_version = register_model_version(self.model_name, self.run_id, artifact_path="model")
            if model_version is None:
                logger.error("Echec enregistrement dans le Model Registry")
                return False

            version = int(model_version.version)
            logger.info("Version %d enregistree dans le registry", version)

            # Promotion automatique si amélioration
            result = promote_model_to_production(
                model_name=self.model_name,
                version=version,
                alias_prod=self.prod_alias,
                metric_keys=["accuracy", "f1"],
            )
            if result.get("success"):
                logger.info("Modele v%d promu en production (alias=%s)", version, self.prod_alias)
            else:
                logger.info("Modele v%d non promu : %s", version, result.get("reason"))

            return True
        except Exception as exc:
            logger.error("Erreur logging MLflow : %s", exc)
            import traceback
            logger.error(traceback.format_exc())
            return False

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def run(self, data_path: str | None = None, db_uri: str | None = None, days: int = 30) -> bool:
        """
        Lance le pipeline complet.

        Args:
            data_path : chemin vers un CSV de transactions (prioritaire)
            db_uri    : URI PostgreSQL (utilisé si data_path est None)
            days      : fenêtre temporelle pour le chargement depuis PG
        """
        logger.info("=" * 60)
        logger.info("PIPELINE DE REENTAINEMENT - debut")
        logger.info("=" * 60)

        if data_path:
            if not self.step_load_data(data_path):
                return False
        elif db_uri:
            if not self.step_load_from_postgres(db_uri, days=days):
                return False
        else:
            logger.error("Fournir data_path ou db_uri")
            return False

        steps = [
            ("Transformation", self.step_transform_data),
            ("Preparation", self.step_prepare_data),
            ("Entrainement", self.step_train),
            ("Evaluation", self.step_evaluate),
            ("MLflow logging + promotion", self.step_log_mlflow),
        ]

        for name, step in steps:
            if not step():
                logger.error("Echec a l'etape : %s", name)
                return False

        logger.info("=" * 60)
        logger.info("REENTAINEMENT TERMINE AVEC SUCCES")
        logger.info("=" * 60)
        return True


# ---------------------------------------------------------------------------
# Entrée CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Pipeline de réentraînement automatique")
    parser.add_argument("--data-path", help="Chemin vers le CSV de transactions")
    parser.add_argument("--db-uri", help="URI PostgreSQL (si pas de CSV)")
    parser.add_argument("--days", type=int, default=30, help="Fenêtre de données depuis PG (jours)")
    parser.add_argument("--model-name", help="Nom du modèle dans MLflow")
    args = parser.parse_args()

    pipeline = RetrainingPipeline(model_name=args.model_name)
    success = pipeline.run(data_path=args.data_path, db_uri=args.db_uri, days=args.days)
    sys.exit(0 if success else 1)
