import numpy as np
import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt


def binary_cross_entropy(pred, target):
    y_pred = torch.from_numpy(pred)
    y_true = torch.from_numpy(target)
    loss = - y_true * torch.log(y_pred) - (1 - y_true) * torch.log(1 - y_pred)
    loss = loss.mean()
    return loss


def categorical_cross_entropy(pred, target):
    y_pred = torch.tensor(pred).float()
    y_true = torch.tensor(target).long()

    log_softmax = y_pred.log()
    ce_loss = -log_softmax.gather(index=y_true.unsqueeze(1), dim=1).squeeze()

    final_loss = ce_loss.mean()
    return final_loss

y_true = np.array([0.])
y_pred = np.array([[0.9, 0.05, 0.05]])

bce_loss = F.nll_loss(torch.tensor(y_pred).log(), torch.tensor(y_true).long())
print(bce_loss)