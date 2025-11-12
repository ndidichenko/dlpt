import torch
import torch.nn as nn


class LogisticRegression(nn.Module):
    def __init__(self, n_features):
        super().__init__()

        self.linear = nn.Linear(n_features, 1, bias=True)

    def forward(self, x):
        x = self.linear(x)

        predictions = torch.sigmoid(x)
        return predictions