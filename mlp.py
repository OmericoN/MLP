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

    def fit(self, X, y, epochs=1000, learning_rate=0.01):
        self.X = X
        self.y = y
        for epoch in range(epochs):
            y_pred = self._forward(X)
            delta = y_pred - y
            for layer in reversed(self.layers):
                delta = layer.backward(delta, learning_rate)
