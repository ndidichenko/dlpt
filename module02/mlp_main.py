import os
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from IPython.display import clear_output

from SystemConfig import *

import MLP

DEVICE, GPU_AVAILABLE = system_config()

bold = f"\033[1m"
reset = f"\033[0m"


num_data = 1000
num_inputs = 1000
num_outputs = 10

X = torch.randn(num_data, num_inputs)
Y = torch.randn(num_data, num_outputs)

def train(model, criterion, optimizer, data, targets, num_epochs):

    model.train()

    for epoch_idx in range(num_epochs):
        clear_output()

        optimizer.zero_grad()

        y_pred = model(data)

        loss = criterion(y_pred, targets)

        loss.backward()

        optimizer.step()

        print(f"{f'{bold}[ Epoch: {epoch_idx + 1} ]{reset}':=^80}")

        train_loss_stat = f"{bold}Loss: {loss:.4f}{reset}"

        print(f"\n{train_loss_stat}")
        print(f"{'='*72}\n")

    return

num_epochs = 100

num_hidden_layer_nodes = 100

model = MLP.MLP(num_inputs, num_hidden_layer_nodes, num_outputs)

loss_function = nn.MSELoss(reduction="sum")

optimizer = optim.SGD(model.parameters(), lr=1e-4)

train(model, loss_function, optimizer, data=X, targets=Y, num_epochs=num_epochs)


model_seq = MLP.MLP(num_inputs, num_hidden_layer_nodes, num_outputs)
optimizer = optim.SGD(model_seq.parameters(), lr=1e-4)
loss_function = nn.MSELoss(reduction="sum")

train(model_seq, loss_function, optimizer, data=X, targets=Y, num_epochs=num_epochs)