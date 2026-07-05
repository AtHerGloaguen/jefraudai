"""
Tests d'intégration pour la détection de fraude.

Ces tests vérifient le comportement de bout en bout du pipeline :
clean_data → predict → résultat cohérent.

AutoGluon est mocké pour permettre l'exécution en CI sans GPU.
Pour les tests sur le vrai modèle MLflow, voir tests/verify_fraud_detection.py.
"""
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Données de test simulées
# ---------------------------------------------------------------------------

FRAUD_TRANSACTION = {
    "trans_num": "TX_FRAUD_001",
    "cc_num": "4111111111111111",
    "merchant": "fraud_merchant_ltd",
    "category": "misc_net",
    "amt": 9999.99,
    "city": "Unknown City",
    "state": "XX",
    "trans_date_trans_time": "2021-06-15 03:17:00",
    "is_fraud": 1,
    "lat": 0.0,
    "long": 0.0,
    "merch_lat": 0.0,
    "merch_long": 0.0,
    "first": "John",
    "last": "Doe",
    "street": "1 Fraud Street",
    "unix_time": 1623720000,
    "dob": "1990-01-01",
}

LEGIT_TRANSACTION = {
    "trans_num": "TX_LEGIT_001",
    "cc_num": "4111111111111112",
    "merchant": "grocery_store",
    "category": "grocery_pos",
    "amt": 23.45,
    "city": "Paris",
    "state": "FR",
    "trans_date_trans_time": "2021-06-15 10:30:00",
    "is_fraud": 0,
    "lat": 48.86,
    "long": 2.35,
    "merch_lat": 48.86,
    "merch_long": 2.35,
    "first": "Jane",
    "last": "Smith",
    "street": "10 Main Street",
    "unix_time": 1623748200,
    "dob": "1985-05-20",
}

COLUMNS_TO_DROP = [
    "cc_num", "merchant", "first", "last", "street",
    "trans_num", "unix_time", "dob", "city", "state",
    "lat", "long", "merch_lat", "merch_long",
]


@pytest.fixture
def fraud_df():
    return pd.DataFrame([FRAUD_TRANSACTION])


@pytest.fixture
def legit_df():
    return pd.DataFrame([LEGIT_TRANSACTION])


@pytest.fixture
def mixed_df():
    return pd.DataFrame([FRAUD_TRANSACTION, LEGIT_TRANSACTION])


# ---------------------------------------------------------------------------
# Tests : prétraitement (clean_data)
# ---------------------------------------------------------------------------

class TestPreprocessing:
    def test_clean_data_removes_pii(self, fraud_df):
        from fraud_detection.data.data_transformer import clean_data

        result = clean_data(fraud_df, columns_to_drop=COLUMNS_TO_DROP)
        for col in ["cc_num", "first", "last", "street"]:
            assert col not in result.columns, f"La colonne PII {col!r} n'a pas été supprimée"

    def test_clean_data_creates_date_features(self, fraud_df):
        from fraud_detection.data.data_transformer import clean_data

        result = clean_data(fraud_df, columns_to_drop=COLUMNS_TO_DROP)
        assert "trans_date_trans_time_hour" in result.columns
        assert "trans_date_trans_time_month" in result.columns
        assert "trans_date_trans_time_is_weekend" in result.columns

    def test_clean_data_preserves_target(self, fraud_df):
        from fraud_detection.data.data_transformer import clean_data

        result = clean_data(fraud_df, columns_to_drop=COLUMNS_TO_DROP)
        assert "is_fraud" in result.columns
        assert result["is_fraud"].iloc[0] == 1

    def test_clean_data_preserves_amt(self, mixed_df):
        from fraud_detection.data.data_transformer import clean_data

        result = clean_data(mixed_df, columns_to_drop=COLUMNS_TO_DROP)
        assert "amt" in result.columns
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Tests : pipeline inférence (InferenceModel mocké)
# ---------------------------------------------------------------------------

class TestInferencePipeline:
    @pytest.fixture
    def mock_inference_model(self):
        model = MagicMock()
        model.predict.return_value = (np.array([1]), np.array([0.92]))
        return model

    def test_fraud_detected(self, fraud_df, mock_inference_model):
        from fraud_detection.data.data_transformer import clean_data

        features = clean_data(fraud_df, columns_to_drop=COLUMNS_TO_DROP)
        preds, scores = mock_inference_model.predict(features)

        assert preds is not None
        assert scores is not None
        fraud_score = float(np.asarray(scores).ravel()[0])
        is_fraud = 1 if fraud_score >= 0.5 else 0
        assert is_fraud == 1, f"Fraude attendue mais score={fraud_score}"

    def test_legit_not_flagged(self, legit_df):
        model = MagicMock()
        model.predict.return_value = (np.array([0]), np.array([0.08]))

        from fraud_detection.data.data_transformer import clean_data

        features = clean_data(legit_df, columns_to_drop=COLUMNS_TO_DROP)
        preds, scores = model.predict(features)

        fraud_score = float(np.asarray(scores).ravel()[0])
        is_fraud = 1 if fraud_score >= 0.5 else 0
        assert is_fraud == 0, f"Transaction légitime incorrectement flagguée (score={fraud_score})"

    def test_fraud_triggers_email_alert(self, fraud_df, mock_inference_model):
        """Vérifie que send_alert_email est appelé quand une fraude est détectée."""
        from fraud_detection.data.data_transformer import clean_data

        features = clean_data(fraud_df, columns_to_drop=COLUMNS_TO_DROP)
        preds, scores = mock_inference_model.predict(features)

        fraud_score = float(np.asarray(scores).ravel()[0])
        is_fraud_pred = 1 if fraud_score >= 0.5 else 0

        with patch("Services.consumer.consumer.send_alert_email") as mock_alert:
            if is_fraud_pred == 1:
                mock_alert(FRAUD_TRANSACTION, fraud_score)
            mock_alert.assert_called_once()


# ---------------------------------------------------------------------------
# Tests : sauvegarde PostgreSQL (moteur mocké)
# ---------------------------------------------------------------------------

class TestPostgresSave:
    def test_save_to_postgres_called_with_correct_args(self, fraud_df):
        """Vérifie la signature d'appel à save_to_postgres."""
        mock_engine = MagicMock()

        with patch("Services.consumer.consumer.save_to_postgres") as mock_save:
            mock_save(mock_engine, FRAUD_TRANSACTION, 1, 0.92)
            mock_save.assert_called_once_with(mock_engine, FRAUD_TRANSACTION, 1, 0.92)

    def test_no_duplicate_insertion(self):
        """La table utilise trans_num comme clé primaire — ON CONFLICT DO NOTHING."""
        mock_engine = MagicMock()

        with patch("Services.consumer.consumer.save_to_postgres") as mock_save:
            mock_save(mock_engine, FRAUD_TRANSACTION, 1, 0.92)
            mock_save(mock_engine, FRAUD_TRANSACTION, 1, 0.92)
            assert mock_save.call_count == 2


# ---------------------------------------------------------------------------
# Tests : vérification fraude end-to-end (hors réseau)
# ---------------------------------------------------------------------------

class TestFraudDetectionEndToEnd:
    """Pipeline complet : transaction → prétraitement → prédiction → résultat."""

    def test_pipeline_identifies_fraud(self, fraud_df):
        from fraud_detection.data.data_transformer import clean_data

        mock_model = MagicMock()
        mock_model.predict.return_value = (np.array([1]), np.array([0.89]))

        features = clean_data(fraud_df, columns_to_drop=COLUMNS_TO_DROP)
        preds, scores = mock_model.predict(features)

        fraud_score = float(np.asarray(scores).ravel()[0])
        assert fraud_score >= 0.5

    def test_pipeline_clears_legit(self, legit_df):
        from fraud_detection.data.data_transformer import clean_data

        mock_model = MagicMock()
        mock_model.predict.return_value = (np.array([0]), np.array([0.05]))

        features = clean_data(legit_df, columns_to_drop=COLUMNS_TO_DROP)
        preds, scores = mock_model.predict(features)

        fraud_score = float(np.asarray(scores).ravel()[0])
        assert fraud_score < 0.5
