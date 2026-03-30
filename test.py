import numpy as np
import pandas as pd
from main import (
    initialize_weights,
    sigmoid,
    weighted_sum,
    relu,
    sigmoid,
    bce,
    forward,
    backprop,
    update,
)

df = pd.DataFrame(
    np.array([[0, 0, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1]]), columns=["x1", "x2", "y"]
)
print(df.head())

if __name__ == "__main__":
    X = df[["x1", "x2"]].to_numpy()
    Y = df[["y"]].to_numpy()
    b = np.random.rand(len(Y[0]))
    W = initialize_weights(len(Y[0]), len(X[0]))
    # for epoch in range(10):
    #     P = np.round(forward(W, X, b))
    #     loss = bce(Y, P, len(Y))
    WE = weighted_sum(W, X, b)
    P = forward(W, X, b)
    L = bce(Y, P)
    (dW, db) = backprop(L, WE, X, W)
    lr = 0.1
    (W, b) = update(dW, db, lr, W, b)

    print(f"the weighted sum is : {WE}")
    print(f"the predicted value is : {P}")
    print(f"the cross entropy loss is : {L}")
