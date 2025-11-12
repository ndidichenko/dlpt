import torch.nn as nn
import torch.nn.functional as F

class Regressor_2(nn.Module):
    def __init__(self, in_features=2, out_features=1, intermediate=10):
        super().__init__()

        self.linear_1 = nn.Linear(in_features=in_features, out_features=intermediate)
        self.linear_2 = nn.Linear(in_features=intermediate, out_features=intermediate)
        self.linear_3 = nn.Linear(in_features=intermediate, out_features=out_features)

    def forward(self, x):
        pred = F.relu(self.linear_1(x))

        pred = F.relu(self.linear_2(pred))

        pred = self.linear_3(pred)
        return pred