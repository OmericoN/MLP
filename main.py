import numpy as np


if __name__ == "__main__":
    # x_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    # print(x_train[0])
    # y_train = np.array([0, 0, 0, 1])  ## AND behavior
    # layer1 = Layer(input=2, output=1)
    # for epoch in range(400):
    #     y_pred = layer1._forward(x_train)
    #     print(f"The loss is: {layer1._loss(y_train, y_pred)}")
    #     layer1._backward(y_train, 0.1)
    # print(layer1._forward(x_train))
    y = np.array([[0, 0], [1, 1], [1, 0], [0, 1]])
    y = y.reshape(-2, 2)
    print(y)
    y = y.reshape((-2, 2))
    print(y)
    print(y.shape)
    bias = np.random.rand(y.shape[1], 1)
    print(bias)
    print(bias.ndim)
