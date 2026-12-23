from functools import partial

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn

ACTIVATIONS = {'relu': nn.ReLU, 'gelu': nn.GELU, 'tanh': nn.Tanh}
LOSSES = {'mse': nn.MSELoss, 'huber': nn.HuberLoss}
OPTIMIZERS = {
    'adam': torch.optim.Adam,
    'adamw': torch.optim.AdamW,
    'sgd': partial(torch.optim.SGD, momentum=0.9),
}


class TorchMLRegressor(RegressorMixin, BaseEstimator):
    """Полносвязная нейросеть на PyTorch с интерфейсом scikit-learn."""

    def __init__(
        self,
        hidden_sizes=(128, 64),
        activation='relu',
        batch_norm=False,
        dropout=0.3,
        optimizer='adam',
        cosine=False,
        loss='mse',
        lr=1e-3,
        weight_decay=1e-3,
        batch_size=None,
        epochs=200,
        random_state=42,
    ):
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.batch_norm = batch_norm
        self.dropout = dropout
        self.optimizer = optimizer
        self.cosine = cosine
        self.loss = loss
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state

    def _build_net(self, n_features):
        """Собирает сеть; Dropout стоит после всех скрытых слоев, кроме последнего."""
        layers = []
        in_size = n_features
        for i, out_size in enumerate(self.hidden_sizes):
            layers.append(nn.Linear(in_size, out_size))
            if self.batch_norm:
                layers.append(nn.BatchNorm1d(out_size))
            layers.append(ACTIVATIONS[self.activation]())
            if i < len(self.hidden_sizes) - 1:
                layers.append(nn.Dropout(self.dropout))
            in_size = out_size
        layers.append(nn.Linear(in_size, 1))
        return nn.Sequential(*layers)

    def _get_batches(self, n_rows):
        """Возвращает номера строк для каждого шага эпохи; без batch_size - все сразу."""
        if self.batch_size is None:
            return [torch.arange(n_rows)]
        return torch.randperm(n_rows).split(self.batch_size)

    def fit(self, X, y):
        """Обучает сеть предсказывать отклонение цели от среднего."""
        torch.manual_seed(self.random_state)
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(np.asarray(y), dtype=torch.float32).reshape(-1, 1)
        self.y_mean_ = y_t.mean()

        self.net_ = self._build_net(X_t.shape[1])
        loss_fn = LOSSES[self.loss]()
        optimizer = OPTIMIZERS[self.optimizer](
            self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        self.net_.train()
        for _ in range(self.epochs):
            for idx in self._get_batches(len(X_t)):
                optimizer.zero_grad()
                loss = loss_fn(self.net_(X_t[idx]), y_t[idx] - self.y_mean_)
                loss.backward()
                optimizer.step()
            if self.cosine:
                scheduler.step()

        return self

    def predict(self, X):
        """Возвращает предсказания в шкале исходной цели."""
        X_t = torch.tensor(X, dtype=torch.float32)
        self.net_.eval()
        with torch.no_grad():
            predictions = self.net_(X_t) + self.y_mean_
        return predictions.numpy().ravel()
