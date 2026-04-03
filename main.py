import numpy as np
from mlp import MLP

if __name__ == "__main__":
    x_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_train = np.array([[0], [1], [1], [0]])  ## AND behavior
    mlp = MLP([2, 2, 1])
    mlp.fit(x_train, y_train, epochs=5000, learning_rate=0.1)
    print(mlp.predict(x_train))
