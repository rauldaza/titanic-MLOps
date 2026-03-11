import pytest
from core.neural_network import NeuralNetwork
import torch

class TestNeuralNetwork:        
    def test_config_missing_keys(self):
        with pytest.raises(ValueError):
            NeuralNetwork(config={'hidden_size': 20})
        with pytest.raises(ValueError):
            NeuralNetwork(config={'features': 10})

    def test_forward(self):
        model = NeuralNetwork({'features': 10, 'hidden_size': 20})
        x = torch.randn((2, 10))
        y = model(x)
        assert y.shape == (2, 1)