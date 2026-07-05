"""Tests unitaires pour fraud_detection.configuration"""
import os
from pathlib import Path

import pytest
import yaml

from fraud_detection.configuration import get_config_value, get_mlflow_config, get_nested, load_config


FIXTURE_CONFIG = {
    "data": {"raw_path": "data/raw/", "target_column": "is_fraud"},
    "mlflow": {
        "tracking_uri": "http://localhost:5000",
        "experiment_name": "Test_Experiment",
        "model_name": "test_model",
        "prod_alias": "prod",
    },
}


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "config.yaml"
    with open(path, "w") as f:
        yaml.dump(FIXTURE_CONFIG, f)
    return path


class TestLoadConfig:
    def test_loads_valid_yaml(self, config_file):
        config = load_config(config_file)
        assert config["data"]["target_column"] == "is_fraud"

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")


class TestGetNested:
    def test_simple_key(self):
        assert get_nested(FIXTURE_CONFIG, "data.target_column") == "is_fraud"

    def test_missing_key_returns_default(self):
        assert get_nested(FIXTURE_CONFIG, "data.missing_key", default="fallback") == "fallback"

    def test_none_config_returns_default(self):
        assert get_nested(None, "any.key", default=42) == 42


class TestGetConfigValue:
    def test_returns_yaml_value(self):
        val = get_config_value(FIXTURE_CONFIG, "mlflow.experiment_name")
        assert val == "Test_Experiment"

    def test_env_overrides_yaml(self, monkeypatch):
        monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "env_experiment")
        val = get_config_value(FIXTURE_CONFIG, "mlflow.experiment_name", env_var="MLFLOW_EXPERIMENT_NAME")
        assert val == "env_experiment"

    def test_returns_default_when_missing(self):
        val = get_config_value(FIXTURE_CONFIG, "mlflow.nonexistent", default="default_val")
        assert val == "default_val"


class TestGetMlflowConfig:
    def test_returns_all_keys(self, config_file):
        config = load_config(config_file)
        mlflow_conf = get_mlflow_config(config)
        assert "tracking_uri" in mlflow_conf
        assert "experiment_name" in mlflow_conf
        assert "model_name" in mlflow_conf
        assert "prod_alias" in mlflow_conf

    def test_env_overrides_tracking_uri(self, config_file, monkeypatch):
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://override:5000")
        config = load_config(config_file)
        mlflow_conf = get_mlflow_config(config)
        assert mlflow_conf["tracking_uri"] == "http://override:5000"
