import os
import gc
import math
import warnings
from dataclasses import dataclass
from IPython.display import clear_output

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.optim.lr_scheduler as lr_scheduler

from tqdm import tqdm
from torchinfo import summary
from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy

from matplotlib.ticker import (MultipleLocator, FormatStrFormatter)

from LeNet5 import *

# plt.style.use('seaborn-v0_8-whitegrid')
warnings.filterwarnings(action='ignore', category=UserWarning)


def seed_everything(seed_value):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_default_device():
    gpu_available = torch.cuda.is_available()
    return torch.device('cuda' if gpu_available else 'cpu'), gpu_available


@dataclass(frozen=True)
class DatasetConfig:
    HEIGHT:      int = 32
    WIDTH:       int = 32
    CHANNELS:    int = 1
    NUM_CLASSES: int = 10
    MEAN:      tuple = (0.2860,)
    STD:       tuple = (0.3530,)
    DATA_ROOT:   str = "data"


@dataclass(frozen=True)
class TrainingConfig:
    BATCH_SIZE:      int = 128
    NUM_EPOCHS:      int = 61
    LEARNING_RATE: float = 0.1
    NUM_WORKERS:     int = 1


def get_data(resize_to=(32, 32), batch_size=32, pin_memory=False, data_root="data", num_workers=0):

    # We will only apply pre-processing transformations to the train and valid dataset.
    preprocessing_transforms = transforms.Compose(
        [
            # Resize image.
            transforms.Resize(resize_to),

            # Re-scale image tensor values between 0-1. image_tensor /= 255
            transforms.ToTensor(),

            # Normalize image by Subtracting mean (0.2860) and divide by variance (0.3530) of the training dataset.
            transforms.Normalize(DatasetConfig.MEAN, DatasetConfig.STD),
        ]
    )

    # Initialize train dataloader
    train_loader = DataLoader(
        datasets.FashionMNIST(root=data_root, train=True, download=True, transform=preprocessing_transforms),
        batch_size=batch_size,
        pin_memory=pin_memory,
        shuffle=True,
        num_workers=num_workers,
    )

    # Initialize valid dataloader
    valid_loader = DataLoader(
        datasets.FashionMNIST(root=data_root, train=False, download=True, transform=preprocessing_transforms),
        batch_size=batch_size,
        pin_memory=pin_memory,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, valid_loader


def denormalize(tensors, *, mean, std):
    for c in range(DatasetConfig.CHANNELS):
        tensors[:, c, :, :].mul_(std[c]).add_(mean[c])

    return torch.clamp(tensors, min=0.0, max=1.0)


def visualize_samples(loader):
    plt.figure(figsize=(18, 8))

    for X, y in loader:
        images = denormalize(X, mean=DatasetConfig.MEAN, std=DatasetConfig.STD).squeeze().numpy()
        target = y.numpy()

        for i in range(8):
            plt.subplot(2, 4, i + 1)
            plt.xticks([])
            plt.yticks([])
            plt.grid(False)
            plt.imshow(images[i], cmap="gray")
            plt.xlabel(target[i], fontsize=20)

        plt.suptitle("Dataset Samples", fontsize=18)
        plt.subplots_adjust(wspace=0.2, hspace=0.2)
        plt.show()
        plt.close()

        break

    return


train_loader, valid_loader = get_data(
    resize_to=(DatasetConfig.HEIGHT, DatasetConfig.WIDTH),
    batch_size=TrainingConfig.BATCH_SIZE,
    data_root=DatasetConfig.DATA_ROOT,
)

visualize_samples(train_loader)

lenet_model = LeNet5(num_classes=DatasetConfig.NUM_CLASSES)

summary(lenet_model, input_size=(1, DatasetConfig.CHANNELS, DatasetConfig.HEIGHT, DatasetConfig.WIDTH))


def train_one_epoch(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: torch.utils.data.DataLoader,
        device: torch.device,
        num_classes: int,
        epoch_idx: int,
        total_epochs: int,
        scheduler: torch.optim.lr_scheduler = None
):
    model.train()

    loss_record = MeanMetric()
    acc_record = MulticlassAccuracy(num_classes=num_classes, average="micro")

    loader_len = len(train_loader)

    with tqdm(total=loader_len, ncols=122, ascii=True) as tq:
        tq.set_description(f"Train :: Epoch : {epoch_idx}/{total_epochs}")

        for data, target in train_loader:
            tq.update(1)

            data = data.to(device)
            target = target.to(device)

            lr = optimizer.param_groups[0]['lr']

            optimizer.zero_grad()

            logits = model(data)

            loss = F.cross_entropy(logits, target)

            loss.backward()

            optimizer.step()

            if scheduler:
                scheduler.step()

            loss_record.update(loss.detach().cpu(), weight=data.shape[0])

            pred = torch.argmax(logits, dim=1)

            acc_record.update(pred.cpu(), target.cpu())

            tq.set_postfix_str(s=f"LR: {lr}, Loss: {loss_record.compute():.4f}, Acc: {acc_record.compute():.4f}")


    epoch_loss = loss_record.compute()
    epoch_acc = acc_record.compute()

    return epoch_loss.item(), epoch_acc.item()


def validate(
        model: nn.Module,
        valid_loader: torch.utils.data.DataLoader,
        device: torch.device,
        num_classes: int,
        epoch_idx: int,
        total_epochs: int
):
    model.eval()

    loss_record = MeanMetric()
    acc_record = MulticlassAccuracy(num_classes=num_classes, average="micro")

    loader_len = len(valid_loader)

    with tqdm(total=loader_len, ncols=122, ascii=True) as tq:
        tq.set_description(f"Valid :: Epoch: {epoch_idx}/{total_epochs}")

        for data, target in valid_loader:
            tq.update(1)

            # Send data and target to GPU device if available.
            data     = data.to(device)
            target = target.to(device)

            with torch.no_grad():
                # Perform forward pass through the model.
                logits = model(data)

            # Calculate Cross-entropy loss.
            loss = F.cross_entropy(logits, target)

            # Record loss.
            loss_record.update(loss.cpu(), weight=data.shape[0])

            # Get the index of node with max score.
            pred = torch.argmax(logits, dim=1)

            # Calculate and record accuracy
            acc_record.update(pred.cpu(), target.cpu())

        valid_epoch_loss = loss_record.compute()
        valid_epoch_acc  = acc_record.compute()

        # Update progress bar description to display epoch log.
        tq.set_postfix_str(s=f"Loss: {valid_epoch_loss:.4f}, Acc: {valid_epoch_acc:.4f}")

    return valid_epoch_loss.item(), valid_epoch_acc.item()


def main(model, optimizer, device, pin_memory=False, scheduler_dict=None):
    train_loader, valid_loader = get_data(
        resize_to   = (DatasetConfig.HEIGHT, DatasetConfig.WIDTH),
        batch_size  = TrainingConfig.BATCH_SIZE,
        pin_memory  = pin_memory,
        data_root   = DatasetConfig.DATA_ROOT,
        num_workers = TrainingConfig.NUM_WORKERS,
    )

    # Accumulate train and valid per epoch metric.
    epoch_train_acc = []
    epoch_valid_acc = []

    epoch_train_loss = []
    epoch_valid_loss = []

    total_epochs = TrainingConfig.NUM_EPOCHS

    if scheduler_dict:
        scheduler = scheduler_dict['scheduler']
        update_per_epoch = scheduler_dict['update_per_epoch']
    else:
        scheduler = None
        update_per_epoch = False


    for epoch in range(total_epochs):
        clear_output()

        train_loss, train_acc = train_one_epoch(model, optimizer, train_loader, device,
                                                DatasetConfig.NUM_CLASSES, epoch+1, total_epochs,
                                                scheduler=None if update_per_epoch else scheduler,
                                                )

        # Perform validation run.
        valid_loss, valid_acc = validate(model, valid_loader, device, DatasetConfig.NUM_CLASSES, epoch+1, total_epochs)

        epoch_train_loss.append(train_loss)
        epoch_valid_loss.append(valid_loss)

        epoch_train_acc.append(train_acc)
        epoch_valid_acc.append(valid_acc)

        # Update learning rate if scheduler works on per-epoch basis.
        if scheduler and update_per_epoch:
            scheduler.step()

    del model
    del optimizer
    del train_loader
    del valid_loader

    gc.collect()
    torch.cuda.empty_cache()

    return epoch_train_acc, epoch_train_loss, epoch_valid_acc, epoch_valid_loss


def initialize_model_optimizer(device, momentum=0.9):
    seed_everything(41)

    model = LeNet5(num_classes=DatasetConfig.NUM_CLASSES)
    model.to(device)

    optimizer = optim.SGD(model.parameters(),
                          lr=TrainingConfig.LEARNING_RATE,
                          momentum=momentum)

    return model, optimizer


DEVICE, GPU_AVAILABLE = get_default_device()

model, optimizer = initialize_model_optimizer(DEVICE, momentum=0.9)

train_acc, train_loss, valid_acc, valid_loss = main(model,
                                                    optimizer,
                                                    DEVICE,
                                                    pin_memory=GPU_AVAILABLE,
                                                    scheduler_dict=None
                                                    )


from torch.optim.lr_scheduler import ExponentialLR


# Dummy model.
model = nn.Linear(3, 2)

# Intiaize dummy Optimizer.
optimizer = optim.SGD(model.parameters(), lr=TrainingConfig.LEARNING_RATE, momentum=0.9)

# Initialize dummy learning rate scheduler.
scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=0.88, verbose=False) # Adjust gamma according to the number of epochs.

lrs = [] # Record intermediate LRs.

for i in range(TrainingConfig.NUM_EPOCHS):
    lrs.append(scheduler.get_last_lr()[-1]) # Get Current LR used for parameter updates.

    # optimizer.step()
    scheduler.step() # Update Learning Rate


plt.plot(lrs) # Plot learning rate curve.
plt.grid(True)
plt.title("ExponentialLR")
plt.xlabel("Epochs")
plt.ylabel("Learning Rate")
plt.show();

print(f"First LR: {lrs[0]}, Last LR: {lrs[-1]}")


# Dummy model.
model = nn.Linear(3, 2)

# Intiaize dummy Optimizer.
optimizer = optim.SGD(model.parameters(), lr=TrainingConfig.LEARNING_RATE, momentum=0.9)

# Initialize dummy learning rate scheduler.
scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[18, 36], gamma=0.1) # Adjust milestones and gamma accordingly.

lrs = [] # Record intermediate LRs.

for i in range(TrainingConfig.NUM_EPOCHS):
    lrs.append(scheduler.get_last_lr()[-1]) # Get Current LR used for parameter updates.

    # optimizer.step()
    scheduler.step() # Update Learning Rate


plt.plot(lrs) # Plot learning rate curve.
plt.grid(True)
plt.title("MultiStepLR")
plt.xlabel("Epochs")
plt.ylabel("Learning Rate")
plt.show();

print(f"First LR: {lrs[0]}, Last LR: {lrs[-1]}")


# Dummy model.
model = nn.Linear(3, 2)

# Intiaize dummy Optimizer.
optimizer = optim.SGD(model.parameters(), lr=TrainingConfig.LEARNING_RATE, momentum=0.9)

# Calculate total training steps.
steps_per_epoch = len(train_loader) # Number of batches.
total_training_steps = TrainingConfig.NUM_EPOCHS * steps_per_epoch

# Initialize dummy learning rate scheduler.
scheduler = lr_scheduler.OneCycleLR(optimizer, max_lr=TrainingConfig.LEARNING_RATE,
                                    total_steps=total_training_steps, final_div_factor=1e2)

lrs = [] # Record intermediate LRs.

for epoch in range(TrainingConfig.NUM_EPOCHS):
    for _ in range(steps_per_epoch):
        lrs.append(scheduler.get_last_lr()[-1]) # Get Current LR used for parameter updates.

        # optimizer.step()
        scheduler.step() # Update Learning Rate


plt.plot(lrs) # Plot learning rate curve.
plt.grid(True)
plt.title("OneCycleLR")
plt.xlabel("Steps")
plt.ylabel("Learning Rate")
plt.show();

print(f"First LR: {lrs[0]}, Last LR: {lrs[-1]}")

# Get available accelearation device.
DEVICE, GPU_AVAILABLE = get_default_device()

# Get Model and Optimizer.
model, optimizer = initialize_model_optimizer(DEVICE, momentum=0.9)

# Calculate total training steps.
steps_per_epoch = len(train_loader)
total_training_steps = TrainingConfig.NUM_EPOCHS * steps_per_epoch

# Initialize learning rate scheduler.
scheduler = lr_scheduler.OneCycleLR(optimizer, max_lr=TrainingConfig.LEARNING_RATE,
                                    total_steps=total_training_steps, final_div_factor=1e2)

scheduler_dict = {
    "scheduler": scheduler,
    "update_per_epoch": False,
}

train_acc_oc, train_loss_oc, valid_acc_oc, valid_loss_oc = main(model,
                                                                optimizer,
                                                                DEVICE,
                                                                pin_memory=GPU_AVAILABLE,
                                                                scheduler_dict=scheduler_dict
                                                                )


# Dummy model.
model = nn.Linear(3, 2)

# Intiaize dummy Optimizer.
optimizer = optim.SGD(model.parameters(), lr=TrainingConfig.LEARNING_RATE, momentum=0.9)

# Calculate total training steps.
steps_per_epoch = len(train_loader)
total_training_steps = TrainingConfig.NUM_EPOCHS * steps_per_epoch

# First restart at the end of 18th epoch.
t_0 = steps_per_epoch * 18 # We can also set it to restart after some specified steps.
t_mult = 2

# Initialize dummy learning rate scheduler.
scheduler = lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=t_0, T_mult=t_mult, eta_min=1e-7)

lrs = [] # Record intermediate LRs.

for epoch in range(TrainingConfig.NUM_EPOCHS):
    for _ in range(steps_per_epoch):
        lrs.append(scheduler.get_last_lr()[-1]) # Get Current LR used for parameter updates.

        # optimizer.step()
        scheduler.step() # Update Learning Rate


plt.plot(lrs) # Plot learning rate curve.
plt.grid(True)
plt.title("CosineAnnealingWarmRestarts")
plt.xlabel("Steps")
plt.ylabel("Learning Rate")
plt.show();

print(f"First LR: {lrs[0]}, Last LR: {lrs[-1]}, Min LR: {min(lrs)}")

# Get available accelearation device.
DEVICE, GPU_AVAILABLE = get_default_device()

# Get Model and Optimizer.
model, optimizer = initialize_model_optimizer(DEVICE, momentum=0.9)

# Set Scheduler parameters.
steps_per_epoch = len(train_loader)
t_0 = steps_per_epoch * 18
t_mult = 2

# Initialize Scheduler.
scheduler = lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=t_0, T_mult=t_mult, eta_min=1e-7)

scheduler_dict = {
    "scheduler": scheduler,
    "update_per_epoch": False,
}

train_acc_cw, train_loss_cw, valid_acc_cw, valid_loss_cw = main(model,
                                                                optimizer,
                                                                DEVICE,
                                                                pin_memory=GPU_AVAILABLE,
                                                                scheduler_dict=scheduler_dict
                                                                )


def plot_results(metrics, ylabel=None, ylim=None, metric_name=None, color=None):
    fig, ax = plt.subplots(figsize=(18, 5))
    # ax.set_facecolor("white")

    if not (isinstance(metric_name, list) or isinstance(metric_name, tuple)):
        metrics = [metrics,]
        metric_name = [metric_name,]

    for idx, metric in enumerate(metrics):
        ax.plot(metric, color=color[idx])

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(ylabel + " per Epoch")
    plt.xlim([0, TrainingConfig.NUM_EPOCHS - 1])
    plt.ylim(ylim)
    # Tailor x-axis tick marks
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    plt.grid(True)
    plt.legend(metric_name)
    plt.tight_layout()
    plt.savefig(f"{ylabel}.png")
    plt.show()


plot_results(
    [train_loss, train_loss_ed, train_loss_ms, train_loss_oc, train_loss_cw],
    ylabel="SGD Training Loss",
    ylim=[0.0, 1.2],
    metric_name=["Fixed Learning Rate", "ExponentialLR", "Multi-Step LR", "OneCycleLR", "CosineAnnealingWarmRestarts"],
    color=["r", "k", "b", "g", "m"],
)