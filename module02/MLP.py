import numpy as np
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from IPython.display import clear_output

class MLP(nn.Module):
    def __init__(self, num_inputs, num_hidden_layer_nodes, num_outputs):
        super().__init__()

        self.linear1 = nn.Linear(num_inputs, num_hidden_layer_nodes)
        self.linear2 = nn.Linear(num_hidden_layer_nodes, num_outputs)

    def forward(self, x):
        x = F.relu(self.linear1(x))

        return self.linear2(x)

class MLP_Sequential(nn.Module):
    def __init__(self, num_inputs, num_hidden_layer_nodes, num_outputs):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(num_inputs, num_hidden_layer_nodes),
            nn.ReLU(),
            nn.Linear(num_hidden_layer_nodes, num_outputs)
        )

    def forward(self, x):
        return self.model(x)