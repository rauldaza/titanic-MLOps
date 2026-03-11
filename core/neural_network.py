import torch.nn as nn
import torch

class NeuralNetwork(nn.Module):
    def __init__(self, config):

        if 'features' not in config or 'hidden_size' not in config:
            raise ValueError("Features and hidden size must be set")

        super().__init__()
        self.linear1 = nn.Linear(config['features'], config['hidden_size'])
        self.gelu = nn.GELU()
        self.linear2 = nn.Linear(config['hidden_size'], 1)
        
    def forward(self, x):
        x = self.linear1(x)
        x = self.gelu(x)
        x = self.linear2(x)
        return x