import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        z = []
        # calculate first layer
        z.append(x @ weights[0] + biases[0])
        for i in range(1,len(weights)):
            z[i-1] = np.maximum(z[i-1],0)
            z.append(z[i-1] @ weights[i] + biases[i])
        return np.round(z[-1],5)
        

