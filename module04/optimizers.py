import os
import gc
import random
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

from matplotlib.ticker import (MultipleLocator, FormatStrFormatter)

from tqdm import tqdm
from torchinfo import summary
from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy

from LeNet5 import *

warnings.filterwarnings(action='ignore', category=UserWarning)

def system_config(SEED_VALUE=42, package_list=None):
    """
    Configures the system environment for PyTorch-based operations.

    Args:
        SEED_VALUE (int): Seed value for random number generation. Default is 42.
        package_list (str): String containing a list of additional packages to install
        for Google Colab or Kaggle. Default is None.

    Returns:
        tuple: A tuple containing the device name as a string and a boolean indicating GPU availability.
    """

    random.seed(SEED_VALUE)
    np.random.seed(SEED_VALUE)
    torch.manual_seed(SEED_VALUE)

    def is_running_in_colab():
        return 'COLAB_GPU' in os.environ

    def is_running_in_kaggle():
        return 'KAGGLE_KERNEL_RUN_TYPE' in os.environ

    #--------------------------------
    # Check for the availability GPUs.
    #--------------------------------
    if torch.cuda.is_available():
        print('Using CUDA GPU')

        # This section for installing packages required by Colab.
        if is_running_in_colab() or is_running_in_kaggle():
            print('Installing required packages...')

        # Set the device to the first CUDA device.
        DEVICE = torch.device('cuda')
        print("Device: ", DEVICE)
        GPU_AVAILABLE = True

        torch.cuda.manual_seed(SEED_VALUE)
        torch.cuda.manual_seed_all(SEED_VALUE)

        # Performance and deterministic behavior.
        torch.backends.cudnn.enabled = True       # Provides highly optimized primitives for DL operations.
        torch.backends.cudnn.deterministic = True # Insures deterministic even when above cudnn is enabled.
        torch.backends.cudnn.benchmark = False    # Setting to True can cause non-deterministic behavior.

    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        print('Using Apple Silicon GPU')

        # Set the device to the Apple Silicon GPU Metal Performance Shader (MPS).
        DEVICE = torch.device("mps")
        print("Device: ", DEVICE)
        # Environment variable that allows PyTorch to fall back to CPU execution
        # when encountering operations that are not currently supported by MPS.
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
        GPU_AVAILABLE = True

        torch.mps.manual_seed(SEED_VALUE)
        torch.use_deterministic_algorithms(True)

    else:
        print('Using CPU')
        DEVICE = torch.device('cpu')
        print("Device: ", DEVICE)
        GPU_AVAILABLE = False

        if is_running_in_colab() or is_running_in_kaggle():
            print('Installing required packages...')
            print('Note: Change runtime type to GPU for better performance.')

        torch.use_deterministic_algorithms(True)

    return str(DEVICE), GPU_AVAILABLE


package_list = "torchmetrics livelossplot torchinfo tqdm"

DEVICE, GPU_AVAILABLE = system_config(package_list=package_list)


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
    NUM_EPOCHS:      int = 11
    LEARNING_RATE: float = 0.001
    NUM_WORKERS:     int = 0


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
            plt.imshow(images[i], cmap='gray')
            plt.xlabel(target[i], fontsize=20)

        plt.suptitle('Dataset Samples', fontsize=18)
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

visualize_samples(valid_loader)


lenet_model = LeNet5(DatasetConfig.NUM_CLASSES, DatasetConfig.CHANNELS)

summary(lenet_model, input_size=(1, DatasetConfig.CHANNELS, DatasetConfig.HEIGHT, DatasetConfig.WIDTH))


def train_one_epoch(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: torch.utils.data.DataLoader,
        device: torch.device,
        num_classes: int,
        epoch_idx: int,
        total_epochs: int,
):
    # Set model to training mode.
    model.train()

    # Torchmetrics classes used to record and calulate loss and accuracy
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

            # Record loss.
            loss_record.update(loss.detach().cpu(), weight=data.shape[0])

            # Get the index of node with max score.
            pred = torch.argmax(logits, dim=1)

            # Calculate and record accuracy.
            acc_record.update(pred.cpu(), target.cpu())

            # Update progress bar description with running mean and accuracy values.
            tq.set_postfix_str(s=f"Loss: {loss_record.compute():.4f}, Acc: {acc_record.compute():.4f}")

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


def main(model, optimizer, device, pin_memory=False):

    # Intialize train and valid dataloaders.
    train_loader, valid_loader = get_data(
        resize_to   = (DatasetConfig.HEIGHT, DatasetConfig.WIDTH),
        batch_size  = TrainingConfig.BATCH_SIZE,
        pin_memory  = pin_memory,
        data_root   = DatasetConfig.DATA_ROOT,
        num_workers = TrainingConfig.NUM_WORKERS
    )

    # Accumulate train and valid per epoch metric.
    epoch_train_acc = []
    epoch_valid_acc = []
    epoch_train_loss = []
    epoch_valid_loss = []

    total_epochs = TrainingConfig.NUM_EPOCHS

    # # # Compile Model.
    # # Uncomment this line if you are using PyTorch 2.0.
    # # Sometimes compilation can also lead to error, do a test run with few epochs
    # # to ensure the code runs without any error. If it doesn't turn off compilation.
    # model = torch.compile(model)

    for epoch in range(total_epochs):
        # Clear display.
        clear_output()

        # Train for one epoch.
        train_loss, train_acc = train_one_epoch(model, optimizer, train_loader, device, DatasetConfig.NUM_CLASSES, epoch+1, total_epochs)

        # Perform validation run.
        valid_loss, valid_acc = validate(model, valid_loader, device, DatasetConfig.NUM_CLASSES, epoch+1, total_epochs)

        # Collect epoch loss and accuracy
        epoch_train_loss.append(train_loss)
        epoch_valid_loss.append(valid_loss)

        epoch_train_acc.append(train_acc)
        epoch_valid_acc.append(valid_acc)

    del model
    del optimizer
    del train_loader
    del valid_loader
    gc.collect()
    torch.cuda.empty_cache()

    return epoch_train_acc, epoch_train_loss, epoch_valid_acc, epoch_valid_loss


# Initialize Model
model = LeNet5(num_classes=DatasetConfig.NUM_CLASSES)
model.to(DEVICE)

# Intiaize Optimizer.
optimizer = optim.SGD(
    model.parameters(),
    lr=TrainingConfig.LEARNING_RATE
)

train_acc_sgd, train_loss_sgd, valid_acc_sgd, valid_loss_sgd = main(model, optimizer, DEVICE, pin_memory=GPU_AVAILABLE)

# Initialize Model
model = LeNet5(num_classes=DatasetConfig.NUM_CLASSES)
model.to(DEVICE)

# Intiaize Optimizer.
optimizer = optim.SGD(
    model.parameters(),
    lr=TrainingConfig.LEARNING_RATE,
    momentum = 0.9  # Changing default value 0 to 0.9
)

train_acc_sgd_m, train_loss_sgd_m, valid_acc_sgd_m, valid_loss_sgd_m = main(model, optimizer, DEVICE, pin_memory=GPU_AVAILABLE)


# Initialize Model
model = LeNet5(num_classes=DatasetConfig.NUM_CLASSES)
model.to(DEVICE)

if DEVICE == 'cuda':
    FUSED = True
else:
    FUSED = False

# Intiaize Optimizer.
optimizer = optim.Adam(
    model.parameters(),
    lr=TrainingConfig.LEARNING_RATE,
    fused=FUSED,
)

train_acc_adam, train_loss_adam, valid_acc_adam, valid_loss_adam = main(model, optimizer, DEVICE, pin_memory=GPU_AVAILABLE)


def plot_results(metrics, ylabel=None, ylim=None, metric_name=None, color=None):
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.set_facecolor("white")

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
    [train_loss_sgd, train_loss_sgd_m, train_loss_rprop, train_loss_adam],
    ylabel="Training Loss",
    ylim=[0.0, 2.5],
    metric_name=["SGD", "SGD+Momentum", "RMSProp", "Adam"],
    color=["r", "b", "k", "g"],
)