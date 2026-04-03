import numpy as np


class Layer:
    _activation_functions = {
        "relu": lambda x: np.maximum(0, x),
        "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    }
    _activation_derivatives = {
        "relu": lambda x: (x > 0).astype(float),
        "sigmoid": lambda x: x * (1 - x),
    }

    def __init__(self, input=3, output=3, activation="sigmoid"):
        self.weights = np.random.rand(output, input)
        self.bias = np.random.rand(1, output)
        self.activation = self._activation_functions.get(activation)
        self.activation_derivative = self._activation_derivatives.get(activation)
        if self.activation is None:
            raise Exception("Invalid activation function")

    def _weighted_sum(self, inputs):
        return np.dot(inputs, self.weights.T) + self.bias

    def forward(self, X):
        self.X = X
        self.Z = self._weighted_sum(X)
        self.y_pred = self.activation(self.Z)
        return self.y_pred

    def _loss(self, y_true, y_pred):
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        L = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return L

    def backward(self, delta, learning_rate):  ## Assume only SGD algorithm by default
        dW = np.dot(delta.T, self.X)
        db = np.sum(delta, axis=0, keepdims=True).T
        self.weights -= learning_rate * dW
        self.bias -= learning_rate * db

    def getYpred(self):
        return self.y_pred
