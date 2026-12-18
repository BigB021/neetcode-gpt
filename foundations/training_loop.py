import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        # X: (n_samples, n_features)
        # y: (n_samples,) targets
        # epochs: number of training iterations
        # lr: learning rate
        #
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        # Initialize w = zeros, b = 0
        # return (np.round(w, 5), round(b, 5))
        n = X.shape[0]
        W = np.zeros(X.shape[1])
        b = np.float64(0)
        lr = np.float64(lr)

        for _ in range(epochs):
            y_hat = X @ W + b
            dL_dW = (2./n) * (X.T @ (y_hat - y))
            dL_db = (2./n) * np.sum(y_hat - y)
            W = W - (lr * dL_dW)
            b = b - (lr * dL_db)
        return (np.round(W, 5), round(b, 5))