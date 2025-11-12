import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def mse_loss(predicted, truth):
    n = len(predicted)

    e = (predicted - truth) ** 2
    mse = sum(e) / n
    return mse


def mae_loss(predicted, truth):
    e = np.abs(predicted - truth)
    mae = e.mean()
    return mae

y_true = np.array([0., 1., 0., 0.])
y_pred = np.array([1., 1., 1., 0.])

mse = F.mse_loss(torch.from_numpy(y_pred), torch.from_numpy(y_true))
print(mse)