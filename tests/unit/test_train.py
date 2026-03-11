import pytest
import torch
import numpy as np

from components.train import LogisticRegressionModel, XGBoostModel, NeuralNetworkModel

@pytest.fixture(autouse=True)
def numpy_seed():
    np.random.seed(42)

@pytest.fixture(autouse=True)
def torch_seed():
    torch.manual_seed(42)

@pytest.fixture
def logistic_regression_model():
    return LogisticRegressionModel({})

@pytest.fixture
def xgboost_model():
    config = {
        'verbosity': 0,
        'n_estimators': 2
    }
    return XGBoostModel(config)

@pytest.fixture
def n_features():
    return 2

@pytest.fixture
def n_train_samples():
    return 50

@pytest.fixture
def n_val_samples():
    return 10

@pytest.fixture
def neural_network_model(n_features):
    config = {
        'training': {
            'epochs': 2,
            'batch_size': 32,
            'learning_rate': 0.001
        },
        'model': {
            'features': n_features,
            'hidden_size': 2,
        }
    }
    return NeuralNetworkModel(config)

@pytest.fixture
def X_train(n_features, n_train_samples):
    return np.random.rand(n_train_samples, n_features)

@pytest.fixture
def y_train(n_train_samples):
    return np.random.randint(0, 2, size=(n_train_samples, 1))

@pytest.fixture
def X_val(n_features, n_val_samples):
    return np.random.rand(n_val_samples, n_features)

@pytest.fixture
def y_val(n_val_samples):
    return np.random.randint(0, 2, size=(n_val_samples, 1))

class TestLogisticRegressionModel:
    def test_train(self, logistic_regression_model, X_train, y_train, X_val, y_val, n_features):

        logistic_regression_model.train(X_train, y_train, X_val, y_val)
        
        coef_after = logistic_regression_model.model.coef_
        intercept_after = logistic_regression_model.model.intercept_

        assert coef_after is not None
        assert intercept_after is not None
        assert coef_after.shape == (1, n_features)
        assert intercept_after.shape == (1,)

class TestXGBoostModel:
    def test_train(self, xgboost_model, X_train, y_train, X_val, y_val, n_features):
        xgboost_model.train(X_train, y_train, X_val, y_val)
        
        feature_importances = xgboost_model.model.feature_importances_

        assert feature_importances is not None
        assert feature_importances.shape == (n_features,)
        
class TestNeuralNetworkModel:
    def test_model_config_missing(self):
        with pytest.raises(ValueError):
            NeuralNetworkModel({})

    def test_training_config(self):
        config = {
            'training': {
                'epochs': 10,
                'batch_size': 32,
                'learning_rate': 0.001
            },
            'model': {
                'features': 2,
                'hidden_size': 10,
            }
        }
        model = NeuralNetworkModel(config)
        assert model.epochs == 10
        assert model.batch_size == 32
        assert model.learning_rate == 0.001

    def test_missing_training_config(self):
        config = {
            'model': {
                'features': 2,
                'hidden_size': 10,
            }
        }
        model = NeuralNetworkModel(config)
        assert model.epochs is None
        assert model.batch_size == 32
        assert model.learning_rate is None

    def test_training_missing_config(self, X_train, y_train, X_val, y_val):
        config = {
            'model': {
                'features': 2,
                'hidden_size': 10,
            }
        }
        model = NeuralNetworkModel(config)
        with pytest.raises(ValueError):
            model.train(X_train, y_train, X_val, y_val)
    
    def test_training(self, neural_network_model, X_train, y_train, X_val, y_val):
        weights_before = [param.detach().cpu().clone().numpy() for param in neural_network_model.model.parameters()]

        neural_network_model.train(X_train, y_train, X_val, y_val)
        
        weights_after = [param.detach().cpu().clone().numpy() for param in neural_network_model.model.parameters()]
        
        assert any(not np.allclose(w_before, w_after) for w_before, w_after in zip(weights_before, weights_after))

class TestContractModel:
    @pytest.mark.parametrize(
        'model',
        [
            'neural_network_model',
            'xgboost_model',
            'logistic_regression_model'
        ]
    )
    def test_predict_contract(self, request, model, X_train, y_train, X_val, y_val):
        model = request.getfixturevalue(model)

        model.train(X_train, y_train, X_val, y_val)
        preds = model.predict(X_train)
        assert preds is not None
        assert not np.any(np.isnan(preds))
        assert preds.shape == (X_train.shape[0],)
        assert np.all(np.isin(preds, (0,1)))

    @pytest.mark.parametrize(
        'model',
        [
            'neural_network_model',
            'xgboost_model',
            'logistic_regression_model'
        ]
    )
    def test_predict_proba_contract(self, request, model, X_train, y_train, X_val, y_val):
        model = request.getfixturevalue(model)

        model.train(X_train, y_train, X_val, y_val)
        preds = model.predict_proba(X_train)
        assert preds is not None
        assert not np.any(np.isnan(preds))
        assert preds.shape == X_train.shape
        assert np.all((0 <= preds) & (preds <= 1))