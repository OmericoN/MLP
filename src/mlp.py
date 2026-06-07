import numpy as np

from layer import Layer


class MLP:
    def __init__(self, layer_dims):
        self.layer_dims = layer_dims
        self.layers = []
        dim_pairs = list(zip(self.layer_dims, self.layer_dims[1:]))
        for i, o in dim_pairs:
            self.layers.append(Layer(input=i, output=o))

    def _forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def _log_loss(self, y_true, y_pred):
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        L = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return L

    def mse(self, y, y_pred):
        loss = np.mean((y_pred - y) ** 2)
        return loss

    def fit(self, X, y, epochs=1000, learning_rate=0.01):

        for epoch in range(epochs):
            y_pred = self._forward(X)
            loss = self.mse(y, y_pred)
            delta = y_pred - y

            for layer in reversed(self.layers):
                delta = layer.backward(delta, learning_rate)

            if epoch % 100 == 0:
                print(f"epoch number: {epoch}, Loss: {loss}")

    def predict(self, X):
        y_pred = self._forward(X)
        return np.round(y_pred).reshape(-1, 1)
