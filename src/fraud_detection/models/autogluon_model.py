"""
Classe dédiée pour AutoGluon TabularPredictor.
Encapsule l'entraînement, l'évaluation et l'inférence AutoGluon
dans une interface cohérente avec le reste du projet.
"""
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

logger = logging.getLogger(__name__)

LABEL_COLUMN = "target"


class AutoGluonModel:
    """
    Wrapper autour de TabularPredictor d'AutoGluon pour la détection de fraude.

    Offre une interface compatible avec le reste du pipeline :
    fit / predict / predict_proba / evaluate / feature_importance.
    """

    def __init__(self, presets: str = "good", num_bag_folds: int = 0, num_stack_levels: int = 0, **ag_kwargs):
        self.presets = presets
        self.num_bag_folds = num_bag_folds
        self.num_stack_levels = num_stack_levels
        self.ag_kwargs = ag_kwargs
        self.predictor = None

    # ------------------------------------------------------------------
    # Entraînement
    # ------------------------------------------------------------------

    def fit(self, X_train, y_train):
        """Entraîne TabularPredictor sur (X_train, y_train)."""
        try:
            from autogluon.tabular import TabularPredictor
        except ImportError as exc:
            raise ImportError("autogluon.tabular est requis pour AutoGluonModel") from exc

        train_data = pd.DataFrame(X_train).copy()
        train_data[LABEL_COLUMN] = y_train.values if hasattr(y_train, "values") else y_train

        self.predictor = TabularPredictor(label=LABEL_COLUMN).fit(
            train_data,
            presets=self.presets,
            num_bag_folds=self.num_bag_folds,
            num_stack_levels=self.num_stack_levels,
            **self.ag_kwargs,
        )
        logger.info("AutoGluonModel entraîné avec succès (presets=%s)", self.presets)
        return self

    # ------------------------------------------------------------------
    # Inférence
    # ------------------------------------------------------------------

    def predict(self, X_data) -> np.ndarray:
        """Prédictions binaires (0 ou 1)."""
        self._check_fitted()
        return self.predictor.predict(pd.DataFrame(X_data)).to_numpy()

    def predict_proba(self, X_data) -> np.ndarray:
        """Scores de probabilité — retourne la colonne classe 1 (fraude)."""
        self._check_fitted()
        proba = self.predictor.predict_proba(pd.DataFrame(X_data))
        if isinstance(proba, pd.DataFrame):
            return proba[1].to_numpy() if 1 in proba.columns else proba.iloc[:, 1].to_numpy()
        arr = np.asarray(proba)
        return arr[:, 1] if arr.ndim == 2 else arr

    # ------------------------------------------------------------------
    # Évaluation
    # ------------------------------------------------------------------

    def evaluate(self, X_test, y_test) -> dict:
        """Retourne les métriques de classification sur (X_test, y_test)."""
        self._check_fitted()
        X_df = pd.DataFrame(X_test).copy()
        test_data = X_df.copy()
        test_data[LABEL_COLUMN] = y_test.values if hasattr(y_test, "values") else y_test

        metrics = {}
        try:
            metrics = self.predictor.evaluate(test_data, silent=True)
        except Exception as exc:
            logger.warning("predictor.evaluate() a échoué: %s", exc)

        preds = self.predictor.predict(X_df)
        metrics["accuracy"] = accuracy_score(y_test, preds)
        metrics["precision"] = precision_score(y_test, preds, average="binary", zero_division=0)
        metrics["recall"] = recall_score(y_test, preds, average="binary", zero_division=0)
        metrics["f1"] = f1_score(y_test, preds, average="binary", zero_division=0)

        logger.info(
            "AutoGluon évaluation — accuracy=%.3f, precision=%.3f, recall=%.3f, f1=%.3f",
            metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1"],
        )
        return metrics

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------

    def feature_importance(self) -> pd.DataFrame:
        """DataFrame d'importance des features (AutoGluon natif)."""
        self._check_fitted()
        return self.predictor.feature_importance()

    def features(self) -> list:
        """Liste ordonnée des features attendues par le modèle."""
        self._check_fitted()
        return self.predictor.features()

    # ------------------------------------------------------------------
    # Persistance
    # ------------------------------------------------------------------

    @property
    def path(self) -> str | None:
        """Chemin du modèle AutoGluon sur disque."""
        return self.predictor.path if self.predictor else None

    def leaderboard(self) -> pd.DataFrame:
        """Classement des sous-modèles internes d'AutoGluon."""
        self._check_fitted()
        return self.predictor.leaderboard(silent=True)

    @classmethod
    def load(cls, path: str) -> "AutoGluonModel":
        """Charge un AutoGluonModel depuis un répertoire AutoGluon sur disque."""
        try:
            from autogluon.tabular import TabularPredictor
        except ImportError as exc:
            raise ImportError("autogluon.tabular est requis pour charger AutoGluonModel") from exc

        instance = cls()
        instance.predictor = TabularPredictor.load(path)
        logger.info("AutoGluonModel chargé depuis %s", path)
        return instance

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def _check_fitted(self):
        if self.predictor is None:
            raise RuntimeError("AutoGluonModel : appeler fit() ou load() avant d'utiliser le modèle")

    def __repr__(self) -> str:
        status = "entraîné" if self.predictor else "non entraîné"
        return f"AutoGluonModel(presets={self.presets!r}, status={status})"
