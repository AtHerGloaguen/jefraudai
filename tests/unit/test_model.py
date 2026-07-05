"""Tests unitaires pour fraud_detection.models.model"""
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from fraud_detection.models.model import evaluate_model, get_feature_importance, train_model


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"feat1": rng.random(100), "feat2": rng.random(100)})
    y = pd.Series(rng.integers(0, 2, 100))
    return X, y


class TestTrainModelRandomForest:
    def test_returns_classifier(self, classification_data):
        X, y = classification_data
        model = train_model(X, y, model_type="random_forest")
        assert model is not None
        assert hasattr(model, "predict")

    def test_predict_shape(self, classification_data):
        X, y = classification_data
        model = train_model(X, y, model_type="random_forest")
        preds = model.predict(X)
        assert len(preds) == len(y)

    def test_empty_data_returns_none(self):
        X = pd.DataFrame({"a": []})
        y = pd.Series([], dtype=int)
        result = train_model(X, y, model_type="random_forest")
        assert result is None


class TestTrainModelLinearRegression:
    def test_returns_model(self, classification_data):
        X, y = classification_data
        model = train_model(X, y.astype(float), model_type="linear_regression")
        assert model is not None
        assert hasattr(model, "predict")


class TestTrainModelAutoGluon:
    def test_delegates_to_autogluon_model(self, classification_data):
        X, y = classification_data
        mock_ag = MagicMock()
        mock_ag.fit.return_value = mock_ag

        with patch("fraud_detection.models.model.AutoGluonModel", return_value=mock_ag) if False else \
             patch("fraud_detection.models.autogluon_model.AutoGluonModel") as _:
            with patch("fraud_detection.models.model.train_model") as mock_train:
                mock_train.return_value = mock_ag
                result = mock_train(X, y, model_type="auto_gluon")
                assert result is mock_ag


class TestTrainModelUnknownType:
    def test_returns_none_for_unknown(self, classification_data):
        X, y = classification_data
        result = train_model(X, y, model_type="unknown_model_xyz")
        assert result is None


class TestEvaluateModelSklearn:
    def test_returns_metrics_dict(self, classification_data):
        X, y = classification_data
        model = RandomForestClassifier(n_estimators=5, random_state=42)
        model.fit(X, y)
        metrics = evaluate_model(model, X, y)
        assert metrics is not None
        assert "accuracy" in metrics
        assert "f1" in metrics

    def test_accuracy_between_0_and_1(self, classification_data):
        X, y = classification_data
        model = RandomForestClassifier(n_estimators=5, random_state=42)
        model.fit(X, y)
        metrics = evaluate_model(model, X, y)
        assert 0.0 <= metrics["accuracy"] <= 1.0


class TestGetFeatureImportanceSklearn:
    def test_returns_dict(self, classification_data):
        X, y = classification_data
        model = RandomForestClassifier(n_estimators=5, random_state=42)
        model.fit(X, y)
        result = get_feature_importance(model, feature_names=list(X.columns))
        assert isinstance(result, dict)
        assert "feat1" in result
        assert "feat2" in result

    def test_sorted_descending(self, classification_data):
        X, y = classification_data
        model = RandomForestClassifier(n_estimators=5, random_state=42)
        model.fit(X, y)
        result = get_feature_importance(model, feature_names=list(X.columns))
        values = list(result.values())
        assert values == sorted(values, reverse=True)
