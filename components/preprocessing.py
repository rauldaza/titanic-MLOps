from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin

import torch

class LRPreprocessing(BaseEstimator, TransformerMixin):

    def __init__(self, config):
        self.config = config
        self.numeric_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])

        self.categoric_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('scaler', OneHotEncoder())
        ])

        self.preprocessor = ColumnTransformer([
            ('categoric_pipeline', self.categoric_pipeline, config['categorical_features']),
            ('numeric_pipeline', self.numeric_pipeline, config['numerical_features'])
        ])

    def fit(self, X, y):
        return self.preprocessor.fit(X, y)

    def transform(self, X):
        return self.preprocessor.transform(X)

# class XGBoostPreprocessing(BaseEstimator, TransformerMixin):

#     def __init__(self, config):
#         self.config = config

#         self.numeric_pipeline = Pipeline([
#             ('imputer', SimpleImputer(strategy='mean'))
#         ])

#         self.categoric_pipeline = Pipeline([
#             ('scaler', OrdinalEncoder())
#         ])

#         self.preprocessor = ColumnTransformer([
#             ('categoric_pipeline', self.categoric_pipeline, config['categorical_features']),
#             ('numeric_pipeline', self.numeric_pipeline, config['numerical_features'])
#         ])

#     def fit(self, X, y):
#         return self.preprocessor.fit(X, y)

#     def transform(self, X):
#         return self.preprocessor.transform(X)