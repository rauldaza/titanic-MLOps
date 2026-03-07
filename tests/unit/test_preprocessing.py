import pytest

from components.preprocessing import LRPreprocessing#, XGBoostPreprocessing

import pandas as pd
from pandas.api.types import is_numeric_dtype
import numpy as np

@pytest.fixture
def config():
    return {
        'categorical_features': ['Sex'],
        'numerical_features': ['SibSp']
    }
@pytest.fixture
def df():
    return pd.DataFrame({
        'Sex': ['Male', None, 'Female', 'Female'],
        'SibSp': [1, 4, None, 2],
        'Survived': [0, 1, 1, 0]
    })

@pytest.fixture
def lr_transformed_df(lr_processing, df):
    lr_processing.fit(df.drop('Survived', axis=1), df['Survived'])
    transformed = lr_processing.transform(df.drop('Survived', axis=1))
    return transformed

# @pytest.fixture
# def xgb_transformed_df(xgb_processing, df):
#     xgb_processing.fit(df.drop('Survived', axis=1), df['Survived'])
#     transformed = xgb_processing.transform(df.drop('Survived', axis=1))
#     return transformed

@pytest.fixture
def lr_processing(config):
    return LRPreprocessing(config)

# @pytest.fixture
# def xgboost_preprocessing(config):
#     return XGBoostPreprocessing(config)

class TestLRPreprocessing:
    def test_fit_returns(self, lr_processing, df):
        assert lr_processing.fit(df.drop('Survived', axis=1), df['Survived']) is not None

    def test_transform_shape(self, lr_transformed_df):
        assert lr_transformed_df.shape == (4, 3), 'Transformed should has 3 columns (one more for the categorical feature)'

    def test_transform_dtypes(self, lr_transformed_df):
        assert all([is_numeric_dtype(lr_transformed_df[:, i]) for i in range(lr_transformed_df.shape[-1])])

    def test_transform_imputer(self, lr_transformed_df):
        assert np.isnan(lr_transformed_df).sum() == 0

    def test_transform_scaler(self, lr_transformed_df):
        assert abs(lr_transformed_df[:, -1].std() - 1) < 1e-6
        assert lr_transformed_df[:, -1].mean() < 1e-6

    def test_transform_onehot(self, lr_transformed_df):
        assert np.array_equal(np.unique(lr_transformed_df[:, :2]), np.array([0, 1]))

# class TestXGBoostPreprocessing:
#     def test_fit_returns(self, xgboost_preprocessing, df):
#         assert xgboost_preprocessing.fit(df.drop('Survived', axis=1), df['Survived']) is not None

#     def test_transform_shape(self, xgb_transformed_df):
#         assert xgb_transformed_df.shape == (4, 2)

#     def test_transform_dtypes(self, xgb_transformed_df):
#         assert all([is_numeric_dtype(xgb_transformed_df[:, i]) for i in range(xgb_transformed_df.shape[-1])])