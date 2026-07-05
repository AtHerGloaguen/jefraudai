"""Tests unitaires pour fraud_detection.data.data_transformer"""
import pandas as pd
import pytest

from fraud_detection.data.data_transformer import clean_data, drop_columns, transform_date_columns


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "cc_num": ["1234", "5678"],
        "merchant": ["Merchant A", "Merchant B"],
        "amt": [10.5, 200.0],
        "category": ["grocery", "entertainment"],
        "trans_date_trans_time": ["2021-01-01 10:00:00", "2021-06-15 22:30:00"],
        "is_fraud": [0, 1],
    })


class TestDropColumns:
    def test_drops_listed_columns(self, sample_df):
        result = drop_columns(sample_df, ["cc_num", "merchant"])
        assert "cc_num" not in result.columns
        assert "merchant" not in result.columns
        assert "amt" in result.columns

    def test_ignores_missing_columns(self, sample_df):
        result = drop_columns(sample_df, ["nonexistent_col"])
        assert list(result.columns) == list(sample_df.columns)

    def test_empty_list_returns_copy(self, sample_df):
        result = drop_columns(sample_df, [])
        assert list(result.columns) == list(sample_df.columns)

    def test_none_raises(self):
        with pytest.raises((ValueError, AttributeError)):
            drop_columns(None, ["col"])

    def test_drops_unnamed_columns(self):
        df = pd.DataFrame({"": [1, 2], "amt": [10, 20]})
        result = drop_columns(df, [])
        assert "" not in result.columns
        assert "amt" in result.columns


class TestTransformDateColumns:
    def test_extracts_date_features(self, sample_df):
        df = sample_df.copy()
        df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
        result = transform_date_columns(df, drop_original=True)
        assert "trans_date_trans_time_month" in result.columns
        assert "trans_date_trans_time_hour" in result.columns
        assert "trans_date_trans_time_weekday" in result.columns
        assert "trans_date_trans_time_is_weekend" in result.columns
        assert "trans_date_trans_time" not in result.columns

    def test_keeps_original_if_drop_false(self, sample_df):
        df = sample_df.copy()
        df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
        result = transform_date_columns(df, drop_original=False)
        assert "trans_date_trans_time" in result.columns

    def test_is_weekend_correct(self):
        df = pd.DataFrame({"ts": pd.to_datetime(["2021-01-02", "2021-01-03"])})  # Sat, Sun
        df["ts"] = pd.to_datetime(df["ts"])
        result = transform_date_columns(df, drop_original=True)
        assert result["ts_is_weekend"].tolist() == [1, 1]


class TestCleanData:
    def test_drops_columns_and_transforms_dates(self, sample_df):
        result = clean_data(sample_df, columns_to_drop=["cc_num", "merchant"])
        assert "cc_num" not in result.columns
        assert "merchant" not in result.columns
        assert "trans_date_trans_time_month" in result.columns

    def test_no_columns_to_drop(self, sample_df):
        result = clean_data(sample_df, columns_to_drop=[])
        assert "amt" in result.columns

    def test_none_raises(self):
        with pytest.raises((ValueError, AttributeError)):
            clean_data(None, columns_to_drop=[])
