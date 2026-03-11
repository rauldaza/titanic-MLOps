from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import Adam
from torch.nn import BCEWithLogitsLoss
import torch
from core.neural_network import NeuralNetwork
from abc import ABC, abstractmethod
import logging
import numpy as np

logger = logging.getLogger(__name__)

class BaseModel(ABC):
    @abstractmethod
    def train(self, X_train, y_train, X_val, y_val):
        pass

    @abstractmethod
    def predict(self, X):
        pass

    @abstractmethod
    def predict_proba():
        pass


class LogisticRegressionModel(BaseModel):
    def __init__(self, config):
        self.model = LogisticRegression(**config)

    def train(self, X_train, y_train, X_val, y_val):
        self.model.fit(X_train, y_train.ravel())

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

class XGBoostModel(BaseModel):
    def __init__(self, config):
        self.model = XGBClassifier(**config)

    def train(self, X_train, y_train, X_val, y_val):
        self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)])

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class NeuralNetworkModel(BaseModel):
    def __init__(self, config):
        training_config = config.get('training')
        model_config = config.get('model')

        if model_config is None:
            raise ValueError("Model config must be set")

        self.model = NeuralNetwork(model_config)

        if training_config is not None:
            self.epochs = training_config['epochs']
            self.learning_rate = training_config['learning_rate']
            self.batch_size = training_config['batch_size']
        else:
            self.epochs = None
            self.learning_rate = None
            self.batch_size = 32
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def train(self, X_train, y_train, X_val, y_val):
        if self.epochs is None or self.learning_rate is None:
            raise ValueError("Epochs and learning rate must be set")

        X_train = torch.as_tensor(X_train, dtype=torch.float32)
        y_train = torch.as_tensor(y_train, dtype=torch.float32).view(-1, 1)
        X_val = torch.as_tensor(X_val, dtype=torch.float32)
        y_val = torch.as_tensor(y_val, dtype=torch.float32).view(-1, 1)

        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        val_dataset = TensorDataset(X_val, y_val)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        optimizer = Adam(self.model.parameters(), lr=self.learning_rate)
        loss_fn = BCEWithLogitsLoss()

        for epoch in range(self.epochs):
            self.model.train()

            train_loss = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                preds = self.model(batch_X)
                loss = loss_fn(preds, batch_y)
                train_loss += loss.item()
                loss.backward()
                optimizer.step()

            train_loss /= len(train_loader)

            # Validation
            self.model.eval()

            val_loss = 0

            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    preds = self.model(batch_X)
                    loss = loss_fn(preds, batch_y)
                    val_loss += loss.item()

                val_loss /= len(val_loader)

            logger.info(
                f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
            )

    def predict(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)

        loader = DataLoader(TensorDataset(X), batch_size=self.batch_size)
        
        self.model.eval()
        preds = []
        with torch.no_grad():
            for (batch_X, ) in loader:
                batch_X = batch_X.to(self.device)
                preds.append(self.model(batch_X))
        return np.round(torch.sigmoid(torch.cat(preds)).cpu().numpy().ravel())

    def predict_proba(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)

        loader = DataLoader(TensorDataset(X), batch_size=self.batch_size)
        
        self.model.eval()
        preds = []
        with torch.no_grad():
            for (batch_X, ) in loader:
                batch_X = batch_X.to(self.device)
                preds.append(self.model(batch_X))
        result = torch.sigmoid(torch.cat(preds)).cpu().numpy().ravel()
        return np.stack([1-result, result], axis=1)