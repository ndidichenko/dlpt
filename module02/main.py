import numpy as np
import time
import os
import random

from dataclasses import dataclass
from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torchvision import datasets, transforms as T
from torch.utils.data import DataLoader

from sklearn.metrics import confusion_matrix
import seaborn as sn
import matplotlib.pyplot as plt
from matplotlib.ticker import (MultipleLocator, FormatStrFormatter)

import SystemConfig
import SingleLayerPerceptron
from module02 import MLPClass

plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['image.cmap'] = 'gray'

bold = f"\033[1m"
reset = f"\033[0m"

DEVICE, GPU_AVAILABLE = SystemConfig.system_config()


@dataclass(frozen=True)
class DatasetConfig:
    NUM_CLASSES: int = 10
    BATCH_SIZE: int = 32
    NUM_WORKERS: int = 2
    DATA_ROOT: str = "DATA_MNIST"


@dataclass(frozen=True)
class TrainingConfig:
    EPOCHS: int = 6
    LEARNING_RATE: float = .01


def get_data(root_dir, batch_size, num_workers=1):
    preprocess_transforms = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[.1307], std=[.3081])
    ])

    train_dataset = datasets.MNIST(root_dir,
                                   train=True,
                                   download=True,
                                   transform=preprocess_transforms)

    validation_dataset = datasets.MNIST(root_dir,
                                        train=False,
                                        transform=preprocess_transforms)

    train_loader = DataLoader(dataset=train_dataset,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers)
    validation_loader = DataLoader(dataset=validation_dataset,
                                   batch_size=batch_size,
                                   shuffle=False,
                                   num_workers=num_workers)

    return train_loader, validation_loader


data_config = DatasetConfig()

train_loader, _ = get_data(
    root_dir=data_config.DATA_ROOT,
    batch_size=data_config.BATCH_SIZE,
    num_workers=0,
)

image_batch, _ = next(iter(train_loader))

rand_idx = random.choice(range(len(image_batch)))

# plt.imshow(image_batch[rand_idx].squeeze())
# plt.title(r"$\bf{Sample\ Example}$", fontsize=14)
# plt.show()

def train(DEVICE: torch.device,
          model: nn.Module,
          optimizer: torch.optim.Optimizer,
          train_loader: torch.utils.data.DataLoader,
          epoch_idx: int,
          ) -> Tuple[float, float]:

    model.train()
    model.to(DEVICE)

    step_loss = 0
    step_accuracy = 0

    for data, target in train_loader:
        data, target = data.to(DEVICE), target.to(DEVICE)

        optimizer.zero_grad()

        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()
        prob = output.detach().softmax(dim=1)
        pred_idx = prob.argmax(dim=1)
        step_loss += loss.item() * data.shape[0]
        step_accuracy += (pred_idx.cpu() == target.cpu()).sum()

    epoch_loss = float(step_loss / len(train_loader.dataset))
    epoch_acc = float(step_accuracy / len(train_loader.dataset))
    print(f"{f'{bold}[ Epoch: {epoch_idx} ]{reset}':=^80}")

    train_loss_stat = f"{bold}Train Loss: {epoch_loss:.4f}{reset}"
    train_acc_stat = f"{bold}Train Acc: {epoch_acc:.4f}{reset}"

    print(f"\n{train_loss_stat:<30}{train_acc_stat}")
    return epoch_loss, epoch_acc


def validate(
        DEVICE: torch.device,
        model: nn.Module,
        test_loader: torch.utils.data.DataLoader,
) -> Tuple[float, float]:
    model.eval()
    model.to(DEVICE)

    step_loss = 0
    step_accuracy = 0

    for data, target in test_loader:
        data, target = data.to(DEVICE), target.to(DEVICE)

        with torch.no_grad():
            output = model(data)

        test_loss = F.cross_entropy(output, target).item()

        prob = output.softmax(dim=1)
        pred_idx = prob.argmax(dim=1)

        step_loss += test_loss * data.shape[0]
        step_accuracy += (pred_idx.cpu() == target.cpu()).sum()

    test_loss = float(step_loss / len(test_loader.dataset))
    test_acc = float(step_accuracy / len(test_loader.dataset))

    return test_loss, test_acc


def plot_results(metrics, ylabel=None, ylim=None, metric_name=None, color=None):
    fig, ax = plt.subplots(figsize=(18,5))

    if not (isinstance(metric_name, list) or isinstance(metric_name, tuple)):
        metrics = [metrics,]
        metric_name = [metric_name,]

    for idx, metric in enumerate(metrics):
        ax.plot(metric, color=color[idx])

    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(ylabel)
    plt.xlim([0, TrainingConfig.EPOCHS-1])
    plt.ylim(ylim)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    plt.grid(True)
    plt.legend(metric_name)
    plt.show()

train_config = TrainingConfig()
dataset_config = DatasetConfig()

num_epochs = train_config.EPOCHS

model = SingleLayerPerceptron.SingleLayerPerceptron(num_classes=dataset_config.NUM_CLASSES)

optimizer = optim.SGD(model.parameters(), lr=train_config.LEARNING_RATE)

train_loss_history = []
train_acc_history = []

valid_loss_history = []
valid_acc_history = []

train_loader, valid_loader = get_data(root_dir=data_config.DATA_ROOT,
                                      batch_size=dataset_config.BATCH_SIZE,
                                      num_workers=0)

t_begin = time.time()
# for epoch in range(num_epochs):
#     train_loss, train_acc = train(DEVICE, model, optimizer, train_loader, epoch + 1)
#     valid_loss, valid_acc = validate(DEVICE, model, valid_loader)
#
#     train_loss_history.append(train_loss)
#     train_acc_history.append(train_acc)
#
#     valid_loss_history.append(valid_loss)
#     valid_acc_history.append(valid_acc)

# train_loss = train_loss_history
# train_acc  = train_acc_history
# valid_loss = valid_loss_history
# valid_acc  = valid_acc_history
#
# plot_results([ train_acc, valid_acc ],
#              ylabel="Accuracy",
#              ylim = [0.0, 1.0],
#              metric_name=["Training Accuracy", "Validation Accuracy"],
#              color=["g", "b"])
#
# max_loss = max(max(train_loss), max(valid_loss))
#
# plot_results([ train_loss, valid_loss ],
#              ylabel="Loss",
#              ylim = [0.0, max_loss],
#              metric_name=["Training Loss", "Validation Loss"],
#              color=["g", "b"]);


train_config = TrainingConfig()
dataset_config = DatasetConfig()

num_epochs = train_config.EPOCHS

model_mlp = MLPClass.MLP(num_classes=dataset_config.NUM_CLASSES)

optimizer = optim.SGD(model_mlp.parameters(), lr=train_config.LEARNING_RATE)

train_loss_history = []
train_acc_history  = []

valid_loss_history = []
valid_acc_history  = []

# trainig time measurement
t_begin = time.time()
for epoch in range(num_epochs):

    train_loss, train_acc = train(DEVICE, model_mlp, optimizer, train_loader, epoch+1)
    valid_loss, valid_acc = validate(DEVICE, model_mlp, valid_loader)

    train_loss_history.append(train_loss)
    train_acc_history.append(train_acc)

    valid_loss_history.append(valid_loss)
    valid_acc_history.append(valid_acc)

print(f"Total time: {(time.time() - t_begin):.2f}s")

# Retrieve training results.
train_loss = train_loss_history
train_acc  = train_acc_history
valid_loss = valid_loss_history
valid_acc  = valid_acc_history

plot_results([ train_acc, valid_acc ],
             ylabel="Accuracy",
             ylim = [0.0, 1.0],
             metric_name=["Training Accuracy", "Validation Accuracy"],
             color=["g", "b"])

max_loss = max(max(train_loss), max(valid_loss))

plot_results([ train_loss, valid_loss ],
             ylabel="Loss",
             ylim = [0.0, max_loss],
             metric_name=["Training Loss", "Validation Loss"],
             color=["g", "b"]);