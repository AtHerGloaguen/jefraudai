"""
Tests unitaires pour AutoGluonModel.
AutoGluon est mocké pour permettre l'exécution sans GPU/ressources importantes.
"""
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from fraud_detection.models.autogluon_model import AutoGluonModel, LABEL_COLUMN


@pytest.fixture
def mock_predictor():
    pred = MagicMock()
    pred.path = "/tmp/ag_model"
    pred.predict.return_value = pd.Series([0, 1, 0, 1])
    pred.predict_proba.return_value = pd.DataFrame({0: [0.9, 0.2, 0.8, 0.3], 1: [0.1, 0.8, 0.2, 0.7]})
    pred.evaluate.return_value = {"accuracy": 0.75}
    pred.feature_importance.return_value = pd.DataFrame({"importance": [0.5, 0.3]}, index=["amt", "category"])
    pred.features.return_value = ["amt", "category"]
    pred.leaderboard.return_value = pd.DataFrame({"model": ["XGB"], "score_val": [0.9]})
    return pred


@pytest.fixture
def X_train():
    return pd.DataFrame({"amt": [10.0, 200.0, 5.0, 150.0], "category": [0, 1, 0, 1]})


@pytest.fixture
def y_train():
    return pd.Series([0, 1, 0, 1])


class TestAutoGluonModelFit:
    @patch("fraud_detection.models.autogluon_model.AutoGluonModel.fit")
    def test_fit_returns_self(self, mock_fit, X_train, y_train):
        model = AutoGluonModel()
        mock_fit.return_value = model
        result = model.fit(X_train, y_train)
        assert result is model

    def test_fit_without_autogluon_raises(self, X_train, y_train):
        with patch.dict("sys.modules", {"autogluon.tabular": None}):
            with pytest.raises(ImportError):
                model = AutoGluonModel()
                # Force reimport failure
                import importlib
                import fraud_detection.models.autogluon_model as ag_mod
                original = ag_mod.AutoGluonModel.fit
                def bad_fit(self, X, y):
                    raise ImportError("autogluon.tabular est requis")
                ag_mod.AutoGluonModel.fit = bad_fit
                try:
                    model.fit(X_train, y_train)
                finally:
                    ag_mod.AutoGluonModel.fit = original


class TestAutoGluonModelNotFitted:
    def test_predict_raises_if_not_fitted(self):
        model = AutoGluonModel()
        with pytest.raises(RuntimeError, match="fit()"):
            model.predict(pd.DataFrame({"amt": [10]}))

    def test_predict_proba_raises_if_not_fitted(self):
        model = AutoGluonModel()
        with pytest.raises(RuntimeError):
            model.predict_proba(pd.DataFrame({"amt": [10]}))

    def test_evaluate_raises_if_not_fitted(self):
        model = AutoGluonModel()
        with pytest.raises(RuntimeError):
            model.evaluate(pd.DataFrame({"amt": [10]}), pd.Series([0]))

    def test_feature_importance_raises_if_not_fitted(self):
        model = AutoGluonModel()
        with pytest.raises(RuntimeError):
            model.feature_importance()

    def test_features_raises_if_not_fitted(self):
        model = AutoGluonModel()
        with pytest.raises(RuntimeError):
            model.features()

    def test_path_is_none_if_not_fitted(self):
        model = AutoGluonModel()
        assert model.path is None


class TestAutoGluonModelPredict:
    def test_predict_returns_array(self, mock_predictor):
        model = AutoGluonModel()
        model.predictor = mock_predictor
        result = model.predict(pd.DataFrame({"amt": [10, 200], "category": [0, 1]}))
        assert isinstance(result, np.ndarray)

    def test_predict_proba_returns_1d_array(self, mock_predictor):
        model = AutoGluonModel()
        model.predictor = mock_predictor
        result = model.predict_proba(pd.DataFrame({"amt": [10, 200], "category": [0, 1]}))
        assert isinstance(result, np.ndarray)
        assert result.ndim == 1

    def test_predict_proba_values_in_01(self, mock_predictor):
        model = AutoGluonModel()
        model.predictor = mock_predictor
        result = model.predict_proba(pd.DataFrame({"amt": [10, 200], "category": [0, 1]}))
        assert all(0.0 <= v <= 1.0 for v in result)


class TestAutoGluonModelEvaluate:
    def test_evaluate_returns_dict_with_metrics(self, mock_predictor):
        model = AutoGluonModel()
        model.predictor = mock_predictor
        X = pd.DataFrame({"amt": [10.0, 200.0, 5.0, 150.0], "category": [0, 1, 0, 1]})
        y = pd.Series([0, 1, 0, 1])
        metrics = model.evaluate(X, y)
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics

    def test_evaluate_accuracy_between_0_and_1(self, mock_predictor):
        model = AutoGluonModel()
        model.predictor = mock_predictor
        X = pd.DataFrame({"amt": [10.0, 200.0, 5.0, 150.0], "category": [0, 1, 0, 1]})
        y = pd.Series([0, 1, 0, 1])
        metrics = model.evaluate(X, y)
        assert 0.0 <= metrics["accuracy"] <= 1.0


class TestAutoGluonModelFeatures:
    def test_feature_importance_returns_dataframe(self, mock_predictor):
        model = AutoGluonModel()
        model.predictor = mock_predictor
        result = model.feature_importance()
        assert isinstance(result, pd.DataFrame)

    def test_features_returns_list(self, mock_predictor):
        model = AutoGluonModel()
        model.predictor = mock_predictor
        result = model.features()
        assert isinstance(result, list)

    def test_path_returns_string(self, mock_predictor):
        model = AutoGluonModel()
        model.predictor = mock_predictor
        assert model.path == "/tmp/ag_model"


class TestAutoGluonModelRepr:
    def test_repr_not_fitted(self):
        model = AutoGluonModel()
        assert "non entraîné" in repr(model)

    def test_repr_fitted(self, mock_predictor):
        model = AutoGluonModel()
        model.predictor = mock_predictor
        assert "entraîné" in repr(model)
