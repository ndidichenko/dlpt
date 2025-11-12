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
import torch.nn.functional as F
from torch.nn.functional import cross_entropy

import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.ops import Conv2dNormActivation


from tqdm import tqdm
from torchinfo import summary
from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy

from matplotlib.ticker import (MultipleLocator, FormatStrFormatter)


# For plotting training and validation metrics.
from livelossplot import PlotLosses
from livelossplot.outputs import MatplotlibPlot, ExtremaPrinter

warnings.filterwarnings(action='ignore', category=UserWarning)

# Text formatting
BOLD = "\033[1m"
END = "\033[0m"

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
    HEIGHT:      int = 28
    WIDTH:       int = 28
    CHANNELS:    int = 1
    NUM_CLASSES: int = 10
    MEAN:      tuple = (0.2860,)
    STD:       tuple = (0.3530,)
    DATA_ROOT:   str = "data"


@dataclass(frozen=True)
class TrainingConfig:
    BATCH_SIZE:      int = 128
    NUM_EPOCHS:      int = 5
    LEARNING_RATE: float = 1e-3
    WARMUP_EPOCHS:   int = 10
    DECAY_RATE:    float = 0.1
    NUM_WORKERS:     int = 0


def get_data(resize_to=(32, 32), batch_size=32, pin_memory=False, data_root="data", num_workers=0, data_augmentation=False):

    # Dataset mean and std.
    MEAN, STD = DatasetConfig.MEAN, DatasetConfig.STD

    common_transforms = transforms.Compose([
        transforms.Resize(resize_to),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # if data_augmentation is true data augmentation is applied.
    if data_augmentation:
        train_transforms = transforms.Compose([
            transforms.Resize(resize_to),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=(-0.1, 0.1), translate=(0.1, 0.1), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])

    else:
        train_transforms = common_transforms

    # Initialize train dataloader
    train_loader = DataLoader(
        datasets.FashionMNIST(root=data_root, train=True, download=True, transform=train_transforms),
        batch_size=batch_size,
        pin_memory=pin_memory,
        shuffle=True,
        num_workers=num_workers,
    )

    # Initialize valid dataloader
    valid_loader = DataLoader(
        datasets.FashionMNIST(root=data_root, train=False, download=True, transform=common_transforms),
        batch_size=batch_size * 2,
        pin_memory=pin_memory,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, valid_loader


# This function is used for reversing the Normalization step performed during image preprocessing.
# Note the mean and std values must match the ones used.

def denormalize(tensors, *, mean, std):
    """Denormalizes image tensors using mean and std provided
    and clip values between 0 and 1"""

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
    data_augmentation=True,

)

visualize_samples(train_loader)


def train_one_epoch(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: torch.utils.data.DataLoader,
        device: torch.device,
        num_classes: int,
        epoch_idx: int,
        total_epochs: int,
        scheduler: torch.optim.lr_scheduler=None,
):
    # Set model in training mode.
    model.train()

    loss_record = MeanMetric()
    acc_record  = MulticlassAccuracy(num_classes=num_classes, average="micro")

    loader_len = len(train_loader)

    with tqdm(total=loader_len, ncols=122, ascii=True) as tq:
        tq.set_description(f"Train :: Epoch: {epoch_idx}/{total_epochs}")

        for data, target in train_loader:
            tq.update(1)

            # Send data and target to GPU device if available.
            data   = data.to(device)
            target = target.to(device)

            # Record current learning rate.
            lr = optimizer.param_groups[0]['lr'] # As all model parameters were passed during optimizer initialization,
            # they all belong to param_group[0]

            # Reset parameters gradient to zero.
            optimizer.zero_grad()

            # Perform forward pass through the model.
            logits = model(data)

            # Calculate Cross-entropy loss.
            loss = F.cross_entropy(logits, target)

            # Find gradients w.r.t training parameters.
            loss.backward()

            # Update parameters using gradients.
            optimizer.step()

            if scheduler: # Scheduler step/ update learning rate.
                scheduler.step()

            # Record loss.
            loss_record.update(loss.detach().cpu(), weight=data.shape[0])

            # Get the index of node with max score.
            pred = torch.argmax(logits, dim=1)

            # Calculate and record accuracy.
            acc_record.update(pred.cpu(), target.cpu())

            # Update progress bar description with running mean and accuracy values.
            tq.set_postfix_str(s=f"LR: {lr}, Loss: {loss_record.compute():.4f}, Acc: {acc_record.compute():.4f}")

    # Get final loss and accuracy.
    # The values are the same as the one displayed for the final iteration.
    epoch_loss = loss_record.compute()
    epoch_acc  = acc_record.compute()

    return epoch_loss.item(), epoch_acc.item()


def validate(
        model: nn.Module,
        valid_loader: torch.utils.data.DataLoader,
        device: torch.device,
        num_classes: int,
        epoch_idx: int,
        total_epochs: int
):

    # Set model in evaluation mode.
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


def get_optimizer_and_scheduler(model, cuda_available=False, use_scheduler: bool = False):
    # Initialize Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=TrainingConfig.LEARNING_RATE,
        amsgrad=True,
        fused=cuda_available,
    )

    scheduler = None

    if use_scheduler:
        lmbda_fn = lambda epoch: 1 / (1 + TrainingConfig.DECAY_RATE * epoch)

        # Intializing Lambda Scheduler
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lmbda_fn)

    return optimizer, scheduler


model = nn.Linear(3, 2)

optimizer, scheduler = get_optimizer_and_scheduler(model, cuda_available=False,use_scheduler= True)

lrs = []
for i in range(TrainingConfig.NUM_EPOCHS):
    lrs.append(scheduler.get_last_lr()[0])
    scheduler.step()

# plt.plot(lrs)
# plt.show()
print(min(lrs), lrs[0], lrs[-1])


def main(model, data_augmentation: bool = False, use_scheduler: bool = False):
    # Get accelerator device.
    DEVICE, GPU_AVAILABLE = get_default_device()

    # Intialize train and valid dataloaders.
    train_loader, valid_loader = get_data(
        resize_to = (DatasetConfig.HEIGHT, DatasetConfig.WIDTH),
        batch_size = TrainingConfig.BATCH_SIZE,
        data_root = DatasetConfig.DATA_ROOT,
        pin_memory = GPU_AVAILABLE,
        num_workers = TrainingConfig.NUM_WORKERS,
        data_augmentation = data_augmentation
    )

    # Send model to DEVICE
    model.to(DEVICE)

    optimizer, scheduler = get_optimizer_and_scheduler(model, cuda_available=GPU_AVAILABLE, use_scheduler=use_scheduler)

    # # # Compile Model.
    # # Uncomment this line if you are using PyTorch 2.0.
    # # Sometimes compilation can also lead to error, do a test run with few epochs
    # # to ensure the code runs without any error. If it doesn't turn off compilation.
    # model = torch.compile(model)

    # Accumulate train and valid epoch metrics.
    epoch_train_acc  = []
    epoch_valid_acc  = []
    epoch_train_loss = []
    epoch_valid_loss = []

    # Plot training and validation epoch logs.
    live_plot = PlotLosses(outputs=[MatplotlibPlot(cell_size=(6, 2)), ExtremaPrinter()])

    for epoch in range(TrainingConfig.NUM_EPOCHS):

        # Train for one epoch.
        train_loss, train_acc = train_one_epoch(model, optimizer, train_loader, DEVICE, DatasetConfig.NUM_CLASSES, epoch+1, TrainingConfig.NUM_EPOCHS, scheduler=None)

        # Perform validation run.
        valid_loss, valid_acc = validate(model, valid_loader, DEVICE, DatasetConfig.NUM_CLASSES, epoch+1, TrainingConfig.NUM_EPOCHS)

        # Update learning rate if scheduler is used.
        if scheduler:
            scheduler.step()

        # Collect loss and accuracy
        epoch_train_loss.append(train_loss)
        epoch_valid_loss.append(valid_loss)
        epoch_train_acc.append(train_acc)
        epoch_valid_acc.append(valid_acc)

        # Plot train and validation statistics.
        live_plot.update({
            "loss": train_loss,
            "val_loss": valid_loss,
            "accuracy": train_acc,
            "val_accuracy": valid_acc,
        })

        live_plot.send()


    # Cleanup
    del model
    del optimizer
    del train_loader
    del valid_loader

    gc.collect()
    torch.cuda.empty_cache()

    return epoch_train_acc, epoch_train_loss, epoch_valid_acc, epoch_valid_loss


def overfit_one_batch(model, total_epochs=100):

    # Get accelerator device.
    DEVICE, GPU_AVAILABLE = get_default_device()

    # Intialize train and valid dataloaders.
    train_loader, _ = get_data(
        resize_to = (DatasetConfig.HEIGHT, DatasetConfig.WIDTH),
        batch_size = TrainingConfig.BATCH_SIZE,
        data_root = DatasetConfig.DATA_ROOT,
        pin_memory = GPU_AVAILABLE,
        num_workers = TrainingConfig.NUM_WORKERS,
        data_augmentation = False
    )

    # Get 1 batch of training data.
    data, target = next(iter(train_loader))

    # Send model, data and target to acceleration device.
    model.to(DEVICE)
    data = data.to(DEVICE)
    target = target.to(DEVICE)

    # Intialize Optimizer.
    optimizer, _ = get_optimizer_and_scheduler(model, use_scheduler=False)

    loss_record = []
    acc_record  = []

    for epoch in range(1, total_epochs+1):

        logits = model(data)                 # Perform forward pass through the model.
        optimizer.zero_grad()                # Reset parameters gradient to zero.
        loss = cross_entropy(logits, target) # Calculate Cross-entropy loss.
        loss.backward()                      # Find gradients w.r.t training parameters.
        optimizer.step()                     # Update parameters using gradients.

        # Record current loss value.
        loss_value = loss.detach().item()
        loss_record.append(loss_value)

        # Calculate and record current accuracy value.
        acc_value = torch.sum(logits.detach().argmax(dim=1) == target) / target.shape[0]
        acc_record.append(acc_value.item())

        # Print logs.
        clear_output(wait=True)
        print(f"{BOLD}{'Epoch':^10}{END}|{BOLD}{'Loss':^15}{END}|{BOLD}{'Acc':^10}{END}")
        print(f"{'':=^35}")
        print(f"{epoch:^10}|{loss_value:^15.8f}|{acc_value:^10.3f}")


    # Plot training loss and accuracy.
    plt.plot(loss_record)
    plt.plot(acc_record)
    plt.title("Overfitting On A Single Batch")
    plt.legend(["loss", "Accuracy"])
    plt.xlabel("Epochs")
    plt.ylabel("Train Loss and Accuracy")
    plt.show();
    print(f"Mean loss: {np.mean(loss_record)}, Min loss: {min(loss_record)}")

    # Cleanup
    del train_loader
    del data
    del target
    del model
    del optimizer
    del loss_record
    del acc_record

    gc.collect()
    torch.cuda.empty_cache()

    return


def small_model(in_channels=1, num_classes=10):
    model = nn.Sequential(
        nn.Conv2d(in_channels=in_channels, out_channels=4, kernel_size=5),

        # ReLU --> MaxPool == MaxPool --> ReLU
        # In this way, ReLU which is applied to each pixel has
        # is faster because the feature map has been shrinked.
        nn.MaxPool2d(kernel_size=2),
        nn.ReLU(inplace=True),

        nn.Conv2d(in_channels=4, out_channels=8, kernel_size=3),
        nn.MaxPool2d(kernel_size=2),
        nn.ReLU(inplace=True),

        nn.Flatten(),

        nn.Linear(in_features=8 * 5 * 5, out_features=100),
        nn.ReLU(inplace=True),

        nn.Linear(in_features=100, out_features=50),
        nn.ReLU(inplace=True),

        nn.Linear(in_features=50, out_features=num_classes)
    )
    return model


model = small_model(in_channels=DatasetConfig.CHANNELS, num_classes=DatasetConfig.NUM_CLASSES)

# Print model summary
# summary(model, input_size=(1, DatasetConfig.CHANNELS, DatasetConfig.HEIGHT, DatasetConfig.WIDTH))

# overfit_one_batch(model, total_epochs=500)

seed_everything(41)

model = small_model(in_channels=DatasetConfig.CHANNELS, num_classes=DatasetConfig.NUM_CLASSES)

# Train the model.
train_acc_exp1, train_loss_exp1, valid_acc_exp1, valid_loss_exp1 = main(model, data_augmentation=False, use_scheduler=False)