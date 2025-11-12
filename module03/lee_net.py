import os
import random
import math
import numpy as np
import time
import copy

from tqdm import tqdm

import requests
from zipfile import ZipFile

from dataclasses import dataclass
from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.optim import lr_scheduler

from torchvision import datasets, transforms as T
from torchvision.transforms import functional

from torchinfo import summary

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import (MultipleLocator, FormatStrFormatter)

plt.rcParams['figure.figsize'] = (12, 9)
bold = f"\033[1m"
reset = f"\033[0m"


def set_seeds():
    SEED_VALUE = 42

    random.seed(SEED_VALUE)
    np.random.seed(SEED_VALUE)
    torch.manual_seed(SEED_VALUE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED_VALUE)
        torch.cuda.manual_seed_all(SEED_VALUE)
        torch.backends.cudnn.deterministic = True
        torch.backend.cudnn.benchmark = True


set_seeds()


@dataclass(frozen=True)
class DatasetConfig:
    NUM_CLASSES: int = 10
    IMG_HEIGHT: int = 32
    IMG_WIDTH: int = 32
    BATCH_SIZE: int = 32
    NUM_WORKERS: int = 0
    DATA_ROOT: str = "DATA_MNIST"


@dataclass(frozen=True)
class TrainingConfig:
    EPOCHS: int = 20
    LEARNING_RATE: float = 1e-2
    CHECKPOINT_DIR: str = "DATA_MNIST_CHECKPOINTS"
    DEVICE: str = "cpu"


def image_preprocess_transforms(img_size: Tuple[int] = (32, 32)):
    preprocess = T.Compose([
        T.Resize(img_size, antialias=True),
        T.ToTensor(),
        T.Normalize(mean=[.1307,], std=[.3081,])
    ])

    return preprocess


def get_data(img_size, root_dir):
    train_test_transforms = image_preprocess_transforms(img_size)

    if os.path.exists(root_dir):
        download = False
    else:
        download = True

    train_dataset = datasets.MNIST(
        root=root_dir,
        download=download,
        train=True,
        transform=train_test_transforms
    )

    test_dataset = datasets.MNIST(
        root=root_dir,
        download=download,
        train=False,
        transform=train_test_transforms
    )

    return train_dataset, test_dataset


def create_data_loaders(train_set, test_set, batch_size, num_workers=0, seed=42):
    train_data, valid_data = random_split(train_set, [.9, .1])

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    print("Dataset Statistics:\n")
    print(f"There are {len(train_data)} training examples")
    print(f"There are {len(valid_data)} validation examples")
    print(f"There are {len(test_set)} test examples")
    print(f"Image data shape: {train_set[0][0].shape}")
    print(f"There are {len(train_set.classes)} classes")
    print("\n\n")

    return train_loader, valid_loader, test_loader


def visualize_samples(sample_set):
    plt.figure(figsize=(18, 8))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.imshow(sample_set[i][0].permute(1,2,0), cmap='gray')
        plt.xlabel(sample_set[i][1])
        plt.axis("off")

    plt.suptitle('Dataset Samples', fontsize=18)
    plt.subplots_adjust(wspace=0.2, hspace=0.2)
    plt.show()


data_config = DatasetConfig()

img_size = (data_config.IMG_WIDTH, data_config.IMG_HEIGHT)
train_set, test_set = get_data(
    img_size=img_size,
    root_dir=data_config.DATA_ROOT
)

# visualize_samples(train_set)


class LeNet5(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self._body = nn.Sequential(
            #First conv layer
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            #Second conv layer
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

        self._head = nn.Sequential(
            nn.Linear(in_features=16 * 5 * 5, out_features=120),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=120, out_features=84),
            nn.ReLU(inplace=True),
            nn.Linear(in_features=84, out_features=num_classes)
        )

    def forward(self, x):
        x = self._body(x)
        x = x.view(x.shape[0], -1)
        x = self._head(x)
        return x



def create_checkpoint_dir(checkpoint_dir):
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    print(f"Checkpoint directory: {checkpoint_dir}")
    return checkpoint_dir


def train(
        train_config: TrainingConfig,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: torch.utils.data.DataLoader,
        epoch_idx: int,
        total_epochs: int
) -> Tuple[float, float]:

    model.train()

    count_sample = 0
    step_loss = 0
    step_accuracy = 0

    status = f"Train:\t{bold}Epoch: {epoch_idx}/{total_epochs}{reset}"

    prog_bar = tqdm(train_loader, bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}')
    prog_bar.set_description(status)

    device = train_config.DEVICE

    for data, target in prog_bar:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)

        loss = F.cross_entropy(output, target)
        loss.backward()

        optimizer.step()
        prob = F.softmax(output, dim=1)
        pred_idx = prob.detach().argmax(dim=1)
        step_loss += loss.item() * data.shape[0]

        step_accuracy += (pred_idx.cpu() == target.cpu()).sum()
        count_sample += data.shape[0]

        step_status = status + f"\tLoss: {float(step_loss/count_sample):.4f}, "
        step_status += f"Acc: {float(step_accuracy/count_sample):.4f}"
        prog_bar.set_description(step_status)

    epoch_loss = float(step_loss / len(train_loader.dataset))
    epoch_acc = float(step_accuracy / len(train_loader.dataset))
    prog_bar.close()

    return epoch_loss, epoch_acc


def validate(
        train_config: TrainingConfig,
        model: nn.Module,
        test_loader: torch.utils.data.DataLoader,
        epoch_idx: int,
        total_epochs: int
) -> Tuple[float, float]:
    model.eval()

    count_sample = 0
    step_loss = 0
    step_accuracy = 0

    status = f"Valid:\t{bold}Epoch: {epoch_idx}/{total_epochs}{reset}"

    prog_bar = tqdm(test_loader, bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}')

    prog_bar.set_description(status)

    device = train_config.DEVICE

    for data, target in prog_bar:
        data, target = data.to(device), target.to(device)

        with torch.no_grad():
            output = model(data)

        test_loss = F.cross_entropy(output, target)

        prob = F.softmax(output, dim=1)
        pred_idx = prob.detach().argmax(dim=1)

        step_loss += test_loss * data.shape[0]

        step_accuracy += (pred_idx.cpu() == target.cpu()).sum()

        count_sample += data.shape[0]

        step_status = status + f"\tLoss: {float(step_loss/count_sample):.4f}, "
        step_status+= f"Acc: {float(step_accuracy/count_sample):.4f}"
        prog_bar.set_description(step_status)


    test_loss = float(step_loss / len(test_loader.dataset))
    test_acc = float(step_accuracy/ len(test_loader.dataset))

    prog_bar.close()

    return test_loss, test_acc


def main(
        model: nn.Module,
        optimizer: Union[optim.SGD, optim.Adam],
        ckpt_dir: str,
        data_config: DatasetConfig,
        train_config: TrainingConfig
) -> dict:

    train_set, test_set = get_data(
        img_size=(DatasetConfig.IMG_HEIGHT, DatasetConfig.IMG_WIDTH),
        root_dir=data_config.DATA_ROOT
    )

    train_loader, valid_loader, _ = create_data_loaders(
        train_set,
        test_set,
        batch_size=data_config.BATCH_SIZE,
        num_workers=data_config.NUM_WORKERS
    )

    best_loss = torch.tensor(np.inf)

    epoch_train_loss = []
    epoch_test_loss = []

    epoch_train_acc = []
    epoch_test_acc = []

    t_begin = time.time()

    for epoch in range(train_config.EPOCHS):

        train_loss, train_acc = train(
            train_config,
            model,
            optimizer,
            train_loader,
            epoch + 1,
            train_config.EPOCHS
        )

        val_loss, val_accuracy = validate(
            train_config,
            model,
            valid_loader,
            epoch + 1,
            train_config.EPOCHS
        )

        train_loss_stat = f"{bold}Train Loss: {train_loss:.4f}{reset}"
        train_acc_stat = f"{bold}Train Acc: {train_acc:.4f}{reset}"

        val_loss_stat = f"{bold}Val Loss: {val_loss:.4f}{reset}"
        val_acc_stat = f"{bold}Val Acc: {val_accuracy:.4f}{reset}"

        print(f"\n{train_loss_stat:<30}{train_acc_stat}")
        print(f"{val_loss_stat:<30}{val_acc_stat}")

        epoch_train_loss.append(train_loss)
        epoch_train_acc.append(train_acc)

        epoch_test_loss.append(val_loss)
        epoch_test_acc.append(val_accuracy)


        if val_loss < best_loss:
            best_loss = val_loss
            print(f"\nModel Improved... Saving Model ... ", end="")
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "LeNet5MNIST.pth"))
            print("Done.\n")

        print(f"{'='*72}\n")

    print(f"Total time: {(time.time() - t_begin):.2f}s, Best Loss: {best_loss:.3f}")

    model.load_state_dict(best_weights)

    history = dict(
        model=model,
        train_loss=epoch_train_loss,
        train_acc=epoch_train_acc,
        valid_loss=epoch_test_loss,
        valid_acc=epoch_test_acc,
        train_config=train_config,
        data_config=data_config
    )

    return history


CKPT_DIR = create_checkpoint_dir(TrainingConfig.CHECKPOINT_DIR)

train_config = TrainingConfig()
dataset_config = DatasetConfig()

model = LeNet5(num_classes=dataset_config.NUM_CLASSES)

print(summary(model,
              input_size=(1, 1, dataset_config.IMG_HEIGHT, dataset_config.IMG_WIDTH),
              row_settings=["var_names"]))

model = model.float().to(train_config.DEVICE)

optimizer = optim.SGD(model.parameters(), lr=train_config.LEARNING_RATE)

history = main(
    model=model,
    optimizer=optimizer,
    ckpt_dir=CKPT_DIR,
    data_config=dataset_config,
    train_config=train_config
)


def plot_results(
        metrics,
        title=None,
        ylabel=None,
        ylim=None,
        metric_name=None,
        color=None,
        training_config=TrainingConfig()):


    fig, ax = plt.subplots(figsize=(15, 4))

    for idx, metric in enumerate(metrics):
        ax.plot(metric, color=color[idx])

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xlim([0, training_config.EPOCHS-1])
    plt.ylim(ylim)
    # Tailor x-axis tick marks
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    ax.xaxis.set_minor_locator(MultipleLocator(1.1))
    plt.grid(True)
    plt.legend(metric_name)
    plt.show()


train_loss = history["train_loss"]
train_acc  = history["train_acc"]
valid_loss = history["valid_loss"]
valid_acc  = history["valid_acc"]


train_config = history["train_config"]

plot_results([ train_acc, valid_acc ],
             ylabel="Accuracy",
             ylim = [0.0, 1.1],
             metric_name=["Training Accuracy", "Validation Accuracy"],
             color=["g", "b"],
             training_config=train_config)

plot_results([ train_loss, valid_loss ],
             ylabel="Loss",
             ylim = [0.0, 0.3],
             metric_name=["Training Loss", "Validation Loss"],
             color=["g", "b"],
             training_config=train_config);

def evaluate_model(
        model: nn.Module,
        device: str,
        test_loader: torch.utils.data.DataLoader
) -> None:

    model.eval()

    count_sample = 0
    step_loss = 0
    step_accuracy = 0

    status = f"Evaluate: "

    prog_bar = tqdm(test_loader, bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}')

    prog_bar.set_description(status)

    for idx, (data, target) in enumerate(prog_bar):
        data, target = data.to(device), target.to(device)

        with torch.no_grad():
            output = model(data)

        test_loss = F.cross_entropy(output, target)

        prob = F.softmax(output, dim=1)

        pred_idx = prob.detach().argmax(dim=1)

        step_loss += test_loss * data.shape[0]
        step_accuracy += (pred_idx.cpu() == target.cpu()).sum()

        count_sample += data.shape[0]

        step_status = status+f"  {bold}Loss: {float(step_loss/count_sample):.4f}{reset}, "
        step_status+= f"{bold}Acc: {float(step_accuracy/count_sample):.4f}{reset}"
        prog_bar.set_description(step_status)

    prog_bar.close()

    print("\n")

    return


def prediction_batch(model: nn.Module, batch_inputs: torch.tensor):
    model.eval()

    with torch.no_grad():
        batch_logits = model(batch_inputs)

    batch_cls_ids = batch_logits.argmax(dim=1)

    return batch_cls_ids.cpu()


def visualize_image_predictions(
        image_batch: torch.tensor,
        preds_batch: torch.tensor,
        target_batch: torch.tensor,
        total_samples: int,
):
    num_cols = 5
    num_rows = math.ceil(total_samples/num_cols)

    font_format = {
        "family": "sans-serif",
        'size': 16,
    }

    fig = plt.figure(figsize=(18, 12))

    for i, (image, pred, target) in enumerate(zip(image_batch, preds_batch, target_batch)):

        image_np = image.squeeze().numpy()

        if pred==target:
            title_color = "g"
        else:
            title_color = "r"

        ax = plt.subplot(num_rows, num_cols, i+1)
        title = f"Tar: {int(target)}, Pred: {int(pred)}"
        title_obj = plt.title(title, fontdict=font_format)
        plt.setp(title_obj, color=title_color)
        plt.axis("off")
        plt.imshow(image_np, cmap="gray")

    plt.subplots_adjust(wspace=0.2, hspace=0.2)
    plt.show()
    return


def plot_predictions(
        model: nn.Module,
        data_loader: torch.utils.data.DataLoader,
        device: str = "cpu"
):
    model = model.to(device)

    evaluate_model(model, device, data_loader)

    random.seed(42)
    num_rows = 4
    num_cols = 5
    num_data = num_rows * num_cols
    shuffled_indices = random.sample(range(len(data_loader.dataset)), num_data)

    image_batch = []
    targets_batch = []

    for idx in shuffled_indices:
        image_trans, target = data_loader.dataset[idx]
        image_batch.append(image_trans)
        targets_batch.append(target)


    image_batch = torch.stack(image_batch).to(device)
    targets_batch = torch.tensor(targets_batch)

    preds_batch = prediction_batch(model, image_batch)

    visualize_image_predictions(
        image_batch.cpu(),
        preds_batch,
        targets_batch,
        num_data
    )

    return


trained_model = history["model"]
dataset_config = history["data_config"]

_, test_set = get_data(
    img_size=(data_config.IMG_HEIGHT, data_config.IMG_WIDTH),
    root_dir=data_config.DATA_ROOT,
)

test_loader = DataLoader(test_set,
                         batch_size=dataset_config.BATCH_SIZE,
                         shuffle=False,
                         num_workers=data_config.NUM_WORKERS)


plot_predictions(model, test_loader, train_config.DEVICE)

