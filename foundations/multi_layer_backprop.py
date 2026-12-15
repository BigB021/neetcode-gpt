import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)
        
        # Forward pass
        x = np.array(x,dtype=np.float64)
        W1 = np.array(W1, dtype=np.float64)
        W2 = np.array(W2, dtype=np.float64)
        b1 = np.array(b1, dtype=np.float64)
        b2 = np.array(b2, dtype=np.float64)

        z1 = x @ W1.T
        z1 = z1 + b1
        a1 = np.maximum(z1, 0)
        z2 = a1 @ W2.T
        z2 = z2 + b2

        # Loss
        L = np.mean((z2 - np.array(y_true,dtype=np.float64))**2)

        # Backward pass
        dL_dz2 = 2 * (z2 - y_true)
        dL_dW2 = dL_dz2[:,None] * a1[None, :]
        dL_da1 = W2.T @ dL_dz2 
        # Relu Mask
        dL_dz1 = dL_da1 * (z1 > 0)   
        dL_dW1 = dL_dz1[:,None] * x[None, :]

        return {
            'loss': np.round(L,4),
            'dW1' : np.round(dL_dW1,4),
            'db1' : np.round(dL_dz1,4),
            'dW2' : np.round(dL_dW2,4),
            'db2' : np.round(dL_dz2,4),
        }
