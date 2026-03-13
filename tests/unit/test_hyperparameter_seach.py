from components.hyperparameter_search import hyperparameter_search

import numpy as np
import pytest

class FakeModel:
    def __init__(self, params):
        self.params = params
    
    def train(self, X_train, y_train, X_val, y_val):
        pass
    
    def predict(self, X):
        return np.random.randint(0, 2, X.shape[0])

    def predict_proba(self, X):
        return np.random.rand(X.shape[0], 2)

class TestHyperparameterSearch:
    def test_hyperparameter_search(self):
        X_train = np.random.rand(100, 10)
        y_train = np.random.randint(0, 2, 100)
        X_val = np.random.rand(100, 10)
        y_val = np.random.randint(0, 2, 100)
        config = {
            'tunable': {
                'max_depth': [3, 5, 7, 9],
                'n_estimators': [10, 50, 100]
            },
            'fixed': {
                'learning_rate': 0.1,
                'subsample': 0.8
            }
        }
        model = FakeModel
        results = hyperparameter_search(X_train, y_train, X_val, y_val, config, model)
        assert len(results) == 10
        assert all('model' in result for result in results)
        assert all('metrics' in result for result in results)
        assert all('roc' in result for result in results)
        assert all('tunable_params' in result for result in results)
        assert all('fixed_params' in result for result in results)

    def test_not_tunable_params(self):
        config = {
            'fixed': {
                'learning_rate': 0.1,
                'subsample': 0.8
            }
        }
        with pytest.raises(ValueError):
            hyperparameter_search(None, None, None, None, config, None)

    def test_not_fixed_params(self):
        config = {
            'tunable': {
                'max_depth': [3, 5, 7, 9],
                'n_estimators': [10, 50, 100]
            }
        }
        with pytest.raises(ValueError):
            hyperparameter_search(None, None, None, None, config, None)