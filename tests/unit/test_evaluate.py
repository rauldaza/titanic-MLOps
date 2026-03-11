import pytest
import numpy as np
import json

from components.evaluate import evaluate

class FakeModel:
    def predict(self, X):
        return np.array([0, 1, 1, 0])

    def predict_proba(self, X):
        return np.array([[0.6, 0.4],
                         [0.1, 0.9],
                         [0.45, 0.55],
                         [0.7, 0.3]])

def test_evaluate():
    model = FakeModel()
    metrics, roc = evaluate(model, None, np.array([0, 1, 1, 0]))

    assert "accuracy" in metrics
    assert "auc" in metrics

    assert "fpr" in roc
    assert "tpr" in roc
    assert "thresholds" in roc
    
    assert json.dumps(metrics)
    assert json.dumps(roc)