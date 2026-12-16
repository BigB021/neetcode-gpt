import torch
import torch.nn as nn
import math
from typing import List
import numpy as np


class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        std = math.sqrt(2/(fan_in + fan_out))
        output = torch.randn(fan_out, fan_in) * std
        return output.tolist()

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        std = math.sqrt(2/fan_in)
        output = torch.randn(fan_out, fan_in) * std
        return output.tolist()

    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        # Use torch.manual_seed(0) once at the start.
        # Sample all weights in layer order with torch.randn(out_dim, in_dim) * std:
        # first (hidden_dim, input_dim), then (hidden_dim, hidden_dim).
        # Keep weights unrounded; do not call the init helpers, which reset the seed.
        # Then sample x = torch.randn(1, input_dim) without resetting the seed.
        # Apply x = torch.relu(x @ W.T) at every layer, with no biases.
        # Return the std of activations after each layer, rounded to 2 decimals.
        # Use round(x.std().item(), 2) with PyTorch's default sample std.
        torch.manual_seed(0)

        weight_matrices = []
        first_mat = torch.randn(hidden_dim, input_dim) * self.get_std(init_type, input_dim, hidden_dim)
        weight_matrices.append(first_mat)

        for i in range(num_layers - 1 ):
            weight_mat = torch.randn(hidden_dim, hidden_dim) * self.get_std(init_type,hidden_dim,hidden_dim)
            weight_matrices.append(weight_mat)
        
        stds = []
        x = torch.randn(1, input_dim)
        for W in weight_matrices:
            x = torch.relu(x @ W.T)
            stds.append(round(x.std().item(), 2))
            
        return stds


    def get_std(self, init_type: str, in_dim: int, out_dim: int):
        if init_type == 'xavier':
            return math.sqrt(2/(in_dim + out_dim))
        elif init_type == 'kaiming':
            return math.sqrt(2/in_dim)
        else:
            return 1.0


