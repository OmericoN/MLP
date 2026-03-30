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
        self.bias = np.random.rand(output, 1)
        self.activation = self._activation_functions.get(activation)
        self.activation_derivative = self._activation_derivatives.get(activation)
        if self.activation is None:
            raise Exception("Invalid activation function")

    def _weighted_sum(self, inputs):
        return np.dot(inputs, self.weights.T) + self.bias

    def _forward(self, X):
        self.X = X
        self.Z = self._weighted_sum(X)
        self.y_pred = self.activation(self.Z)
        return self.y_pred

    def _loss(self, y_true, y_pred):
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        L = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return L

    def _backward(self, Y, learning_rate):  ## Assume only SGD algorithm by default
        delta = self.y_pred - Y
        dW = np.dot(delta.T, self.X)
        db = np.sum(delta, axis=0, keepdims=True).T
        self.weights -= learning_rate * dW
        self.bias -= learning_rate * db


if __name__ == "__main__":
    x_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    print(x_train[0])
    y_train = np.array([[0], [0], [0], [1]])  ## AND behavior
    layer1 = Layer(input=2, output=1)
    for epoch in range(400):
        y_pred = layer1._forward(x_train)
        print(f"The loss is: {layer1._loss(y_train, y_pred)}")
        layer1._backward(y_train, 0.1)
