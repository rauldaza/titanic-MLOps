from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin

import numpy as np

class LRPreprocessing(BaseEstimator, TransformerMixin):

    def __init__(self, config):
        self.config = config
        self.numeric_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])

        self.categoric_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('scaler', OneHotEncoder(sparse_output=False))
        ])

        self.preprocessor = ColumnTransformer([
            ('categoric_pipeline', self.categoric_pipeline, config['categorical_features']),
            ('numeric_pipeline', self.numeric_pipeline, config['numerical_features'])
        ])

    def fit(self, X, y):
        return self.preprocessor.fit(X, y)

    def transform(self, X):
        return self.preprocessor.transform(X)

class XGBoostPreprocessing(BaseEstimator, TransformerMixin):

    def __init__(self, config):
        self.config = config

        self.categoric_pipeline = Pipeline([
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan))
        ])

        self.preprocessor = ColumnTransformer([
            ('categoric_pipeline', self.categoric_pipeline, config['categorical_features']),
        ], remainder='passthrough')

    def fit(self, X, y):
        self.preprocessor.fit(X, y)
        return self

    def transform(self, X):
        return self.preprocessor.transform(X)

class NNPreprocessing(LRPreprocessing):
    def __init__(self, config):
        super().__init__(config)