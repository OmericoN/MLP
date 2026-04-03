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
        self.weights = np.random.randn(output, input)
        self.bias = np.zeros((1, output))
        self.activation = self._activation_functions.get(activation)
        self.activation_derivative = self._activation_derivatives.get(activation)
        if self.activation is None:
            raise Exception("Invalid activation function")

    def _weighted_sum(self, inputs):
        return np.dot(inputs, self.weights.T) + self.bias

    def forward(self, X):
        self.X = X
        self.Z = self._weighted_sum(X)
        self.A = self.activation(self.Z)
        return self.A

    def backward(self, delta, learning_rate):  ## Assume only SGD algorithm by default
        delta = delta * self.activation_derivative(self.A)
        dW = np.dot(delta.T, self.X)
        db = np.sum(delta, axis=0, keepdims=True)
        delta_prev = np.dot(delta, self.weights)
        self.weights -= learning_rate * dW
        self.bias -= learning_rate * db
        return delta_prev

    def getA(self):
        return self.A
