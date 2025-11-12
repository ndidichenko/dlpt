import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

        self.classifier = nn.Sequential(
            nn.Linear(in_features=28*28, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=self.num_classes)
        )


    def forward(self, x):
        x = x.view(x.shape[0], -1)
        x = self.classifier(x)
        return x