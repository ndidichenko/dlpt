class MyModel(nn.Module):
    def __init__(self, input_size=(200, 200), num_classes=3):
        super().__init__()

        self._body = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=5),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=5),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=5),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            #             nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3),
            #             nn.BatchNorm2d(256),
            #             nn.ReLU(True),
            #             nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3),
            #             nn.BatchNorm2d(256),
            #             nn.ReLU(True),
            #             nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3),
            #             nn.BatchNorm2d(256),
            #             nn.ReLU(True),
            #             nn.MaxPool2d(2),
            #             nn.Dropout(0.25),

            #             nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3),
            #             nn.BatchNorm2d(512),
            #             nn.ReLU(True),
            #             nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3),
            #             nn.BatchNorm2d(512),
            #             nn.ReLU(True),
            #             nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3),
            #             nn.BatchNorm2d(512),
            #             nn.ReLU(True),
            #             nn.MaxPool2d(2),
            #             nn.Dropout(0.25)



        )

        self._head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_features=128, out_features=512),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(in_features=512, out_features=100),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(in_features=100, out_features=num_classes)
        )

    def forward(self, x):
        x = self._body(x)
        x = self._head(x)
        return x
