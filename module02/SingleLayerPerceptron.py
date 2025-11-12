import torch.nn as nn

class SingleLayerPerceptron(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.linear = nn.Linear(in_features=28*28, out_features=self.num_classes)


    def forward(self, x):
        x = x.view(x.shape[0], -1)
        y = self.linear(x)
        return y