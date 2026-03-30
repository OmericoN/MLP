import numpy as np


def initialize_weights(n, m):
    """
    @param n : number of output neurons
    @param m : number of inputs
    """
    return np.random.rand(n, m)


def weighted_sum(W, X, b):
    """
    Takes weights, multiplies the inputs and adds the bias
    """
    return np.dot(X, W.T) + b


def forward(W, X, b):
    return sigmoid(weighted_sum(W, X, b))


def relu(s):
    return max(0, s)


def sigmoid(s):
    return 1 / (1 + np.exp(-s))


def sigmoid_derivative(s):
    return s * (1 - s)


def bce(y, p):
    eps = 1e-15
    p = np.clip(p, eps, 1 - eps)
    L = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return L


def backprop(P, Y, L, X, W):
    output_error = Y - P
    output_delta = output_error / sigmoid_derivative(P)


def update(dW, db, lr, W, b):
    W = W - lr * dW
    b = b - lr * db
    return W, b


if __name__ == "__main__":
    pass
