import os
import numpy as np
import random
import requests
import math
import warnings
from IPython.display import clear_output
from zipfile import ZipFile, BadZipFile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from urllib.request import urlretrieve

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torchinfo import summary

from module02.Regressor_1 import Regressor_1
from module02.Regressor_2 import Regressor_2

plt.rcParams['figure.figsize'] = (15, 6)
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 12

warnings.filterwarnings(action='ignore', category=UserWarning)

BOLD = "\033[1m"
END = "\033[0m"

def system_config(SEED_VALUE=42, package_list=None):
    random.seed(SEED_VALUE)
    torch.manual_seed(SEED_VALUE)
    np.random.seed(SEED_VALUE)

    def is_running_in_colab():
        return 'COLAB_GPU' in os.environ

    def is_running_in_kaggle():
        return 'KAGGLE_KERNEL_RUN_TYPE' in os.environ

    if torch.cuda.is_available():
        print('Using CUDA GPU')

        if is_running_in_colab() or is_running_in_kaggle():
            print('Installing required packages...')

        DEVICE = torch.device('cuda')
        print(f"Device: {DEVICE}")
        GPU_AVAILABLE = True

        torch.cuda.manual_seed(SEED_VALUE)
        torch.cuda.manual_seed_all(SEED_VALUE)

        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        print('Using Apple Silicon GPU')

        DEVICE = torch.devie("mps")
        print(f"Device: {DEVICE}")
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
        GPU_AVAILABLE = True

        torch.cuda.manual_seed(SEED_VALUE)
        torch.cuda.manual_seed_all(SEED_VALUE)

    else:
        print('Using CPU')
        DEVICE = torch.device('cpu')
        print(f"Device: {DEVICE}")
        GPU_AVAILABLE = False

        torch.use_deterministic_algorithms(True)

    return str(DEVICE), GPU_AVAILABLE


def download_file(url, save_name):
    response = requests.get(url, stream=True)
    with open(save_name, 'wb') as file:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                file.write(chunk)
    print(f"Downloaded: {save_name}")


def unzip(zip_file_path=None):
    with ZipFile(zip_file_path, 'r') as z:
        z.extractall('./')


package_list = "torchinfo"

DEVICE, GPU_AVAILABLE = system_config(package_list=package_list)
archive_name = "data_auto_mpg"

column_names = ["MPG", "Cylinders", "Displacement", "Horsepower", "Weight", "Acceleration", "Model Year", "Origin"]

raw_dataset = pd.read_csv(
    os.path.join(archive_name, "./auto-mpg.data"),
    names=column_names,
    na_values="?",
    comment='\t',
    sep=" ",
    skipinitialspace=True
)

dataset = raw_dataset.copy()
dataset = dataset.dropna()

train_dataset = dataset.sample(frac=0.8, random_state=42)
test_dataset = dataset.drop(train_dataset.index)

print(train_dataset.shape, test_dataset.shape)

X_train = train_dataset.copy()
X_test = test_dataset.copy()

y_train = X_train.pop('MPG')
y_test = X_test.pop('MPG')


def initialize_model():
    model = nn.Linear(in_features=1, out_features=1, bias=True)
    optimizer = optim.Adam(model.parameters())
    loss_f = nn.MSELoss()

    return model, optimizer, loss_f


def train_model(model, optimizer, loss_f, X, y, num_iter=1000):
    for i in range(num_iter):
        out = model(X)
        optimizer.zero_grad()
        loss = loss_f(out, y)
        loss.backward()
        optimizer.step()


def standardize_data(data):
    mean = np.mean(data)
    std = np.std(data)
    data = (data - mean) / std

    return data


model, optimizer, loss_f = initialize_model()

hp = standardize_data(X_train['Horsepower'])
hp_test = standardize_data(X_test['Horsepower'])

X_train["Horsepower_scaled"] = hp
X_test["Horsepower_scaled"] = hp_test

linear_1d_model = Regressor_1(in_features=1, out_features=1)

batch_size = 1
summary(linear_1d_model, input_size=(batch_size, 1), device='cpu', col_names=("input_size", "output_size", "num_params"))

optimizer = optim.Adam(linear_1d_model.parameters(), lr=0.1)
criterion = nn.L1Loss()

mean_dis = np.mean(X_train["Displacement"])
std_dis = np.std(X_train["Displacement"])
X_train["Displacement_scaled"] =  (X_train["Displacement"] - mean_dis) / std_dis
X_test["Displacement_scaled"]  = (X_test["Displacement"] -  mean_dis) / std_dis


X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(X_train, y_train, test_size=0.3, random_state=0)

loss_curve_train_linear_1d = []
loss_curve_eval_linear_1d = []

X_train_hp = torch.from_numpy(X_train_split["Horsepower_scaled"].values).reshape(-1, 1).to(torch.float32)
y_train_t = torch.from_numpy(y_train_split.values).reshape(-1, 1).to(torch.float32)

X_val_hp = torch.from_numpy(X_val_split["Horsepower_scaled"].values).reshape(-1, 1).to(torch.float32)
y_val_t = torch.from_numpy(y_val_split.values).reshape(-1, 1).to(torch.float32)


for epoch in range(500):
    linear_1d_model.train()

    output = linear_1d_model(X_train_hp)
    loss = criterion(output, y_train_t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_curve_train_linear_1d.append(loss.detach().item())
    linear_1d_model.eval()
    with torch.no_grad():
        output = linear_1d_model(X_val_hp)

    loss = criterion(output, y_val_t)
    loss_curve_eval_linear_1d.append(loss.item())

def plot_loss(loss_curve_train, loss_curve_eval):
    plt.figure(figsize=(15, 5))
    plt.plot(loss_curve_train, label="Loss")
    plt.plot(loss_curve_eval, label="Val Loss")
    plt.ylim([0, 30])
    plt.xlabel("Epoch")
    plt.ylabel("Error [MPG]")
    plt.legend()
    plt.grid(True)
    plt.show()

# plot_loss(loss_curve_train_linear_1d, loss_curve_eval_linear_1d)

hist = pd.DataFrame(
    {
        "loss": loss_curve_train_linear_1d,
        "val_loss": loss_curve_eval_linear_1d
    }
)

print(hist.describe())

x = torch.linspace(X_train["Horsepower"].min(), X_train["Horsepower"].max(), len(X_train["Horsepower"]))

linear_1d_model.eval()

mean_hp = np.mean(X_train['Horsepower'])
std_hp  = np.std(X_train['Horsepower'])

with torch.no_grad():
    y = linear_1d_model((x.view(-1, 1) - mean_hp) / std_hp)

def plot_horsepower(x, y):
    plt.figure(figsize=(15, 5))
    plt.scatter(
        (X_train["Horsepower_scaled"] * std_hp) + mean_hp,
        y_train,
        label="Data",
        color="green",
        alpha=0.5,
        )
    plt.plot(x, y, color="k", label="Predictions")
    plt.xlabel("Horsepower")
    plt.ylabel("MPG")
    plt.grid(True)
    plt.legend()
    plt.show()

# plot_horsepower(x.view(-1, 1).numpy(), y.numpy())


def train_one_epoch(model: nn.Module, optimizer: torch.optim.Optimizer, loss_fn: nn.Module, dataset: tuple):
    data, target = dataset
    model.train()

    outputs = model(data)
    loss = loss_fn(outputs, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.detach().item()


def evaluate(model: nn.Module, loss_fn: nn.Module, dataset: tuple):
    data, target = dataset
    model.eval()

    with torch.no_grad():
        outputs = model(data)

    loss = loss_fn(outputs, target)

    return loss.item()


@torch.inference_mode()
def generate_predictions(model, data):
    model.eval()

    outputs = model(data)

    return outputs


mean_dis = np.mean(X_train["Displacement"])
std_dis  = np.std(X_train["Displacement"])


linear_2d_model = Regressor_1(in_features=2, out_features=1)
batch_size = 1
summary(linear_2d_model, input_size=(batch_size, 2,), device="cpu", col_names=("input_size", "output_size", "num_params"))

optimizer = optim.Adam(linear_2d_model.parameters(), lr=0.1)
criterion = nn.L1Loss()

X_train_hp_dp = torch.from_numpy(X_train_split[['Horsepower_scaled', 'Displacement_scaled']].values).reshape(-1, 2).to(torch.float32)
X_val_hp_dp = torch.from_numpy(X_val_split[['Horsepower_scaled', 'Displacement_scaled']].values).reshape(-1, 2).to(torch.float32)

from tqdm import trange

loss_curve_train_linear_2d = []
loss_curve_eval_linear_2d = []

for epoch in trange(500):
    train_loss = train_one_epoch(linear_2d_model, optimizer, criterion, (X_train_hp_dp, y_train_t))
    val_loss = evaluate(linear_2d_model, criterion, (X_val_hp_dp, y_val_t))

    loss_curve_train_linear_2d.append(train_loss)
    loss_curve_eval_linear_2d.append(val_loss)

# plot_loss(loss_curve_train_linear_2d, loss_curve_eval_linear_2d)

hp_min = (X_train["Horsepower_scaled"].min() * std_hp) + mean_hp
hp_max = (X_train["Horsepower_scaled"].max() * std_hp) + mean_hp
dp_min = (X_train["Displacement_scaled"].min() * std_hp) + mean_dis
dp_max = (X_train["Displacement_scaled"].max() * std_hp) + mean_dis

x_surf, y_surf = np.meshgrid(np.linspace(hp_min, hp_max, 100), np.linspace(dp_min, dp_max, 100))

x_grid = pd.DataFrame(
    {
        'Horsepower': (x_surf.ravel() - mean_hp) / std_hp,
        'Displacement': (y_surf.ravel() - mean_dis) / std_dis
    }
)

pred_y = generate_predictions(linear_2d_model, data=torch.from_numpy(x_grid.values).view(-1,2).float()).numpy()

# fig = plt.figure(figsize=(20, 10))
#
# ax = fig.add_subplot(121, projection='3d')
# ax.scatter((X_train['Horsepower_scaled'] * std_hp) + mean_hp, (X_train['Displacement_scaled'] * std_dis) + mean_dis, y_train, c='green', marker='o', alpha=0.5)
# ax.plot_surface(x_surf, y_surf, pred_y.reshape(x_surf.shape), color='blue', alpha=0.5)
# ax.set_xlabel('Horsepower')
# ax.set_ylabel('Displacement')
# ax.set_zlabel('MPG')
# ax.view_init(9, -40)
#
# ax = fig.add_subplot(122, projection='3d')
# ax.scatter((X_train['Horsepower_scaled'] * std_hp) + mean_hp, (X_train['Displacement_scaled'] * std_dis) + mean_dis, y_train, c='green', marker='o', alpha=0.5)
# ax.plot_surface(x_surf, y_surf, pred_y.reshape(x_surf.shape), color='blue', alpha=0.5)
# ax.set_xlabel('Horsepower')
# ax.set_ylabel('Displacement')
# ax.set_zlabel('MPG')
# ax.view_init(9, 140)
# plt.show()

dnn_1d_model = Regressor_2(in_features=1, out_features=1, intermediate=32)

optimizer = optim.Adam(dnn_1d_model.parameters(), lr=0.01)
criterion = nn.L1Loss()

loss_curve_train_dnn_1d = []
loss_curve_eval_dnn_1d = []

for epoch in trange(500):
    train_loss = train_one_epoch(dnn_1d_model, optimizer, criterion, (X_train_hp, y_train_t))
    val_loss = evaluate(dnn_1d_model, criterion, (X_val_hp, y_val_t))

    loss_curve_train_dnn_1d.append(train_loss)
    loss_curve_eval_dnn_1d.append(val_loss)

# plot_loss(loss_curve_train_dnn_1d, loss_curve_eval_dnn_1d)

x = torch.linspace(X_train["Horsepower"].min(), X_train["Horsepower"].max(), len(X_train["Horsepower"]))
y = generate_predictions(dnn_1d_model, data=((x.view(-1,1) - mean_hp) / std_hp)).numpy()

# plot_horsepower(x, y)

dnn_2d_model = Regressor_2(in_features=2, out_features=1, intermediate=32)
batch_size = 1
summary(dnn_2d_model, input_size=(batch_size, 2,), device="cpu", col_names=("input_size", "output_size", "num_params"))

optimizer = optim.Adam(dnn_2d_model.parameters(), lr=0.01)
criterion = nn.L1Loss()

loss_curve_train_dnn_2d = []
loss_curve_eval_dnn_2d = []

for epoch in trange(500):
    train_loss = train_one_epoch(dnn_2d_model, optimizer, criterion, (X_train_hp_dp, y_train_t))
    val_loss = evaluate(dnn_2d_model, criterion, (X_val_hp_dp, y_val_t))

    loss_curve_train_dnn_2d.append(train_loss)
    loss_curve_eval_dnn_2d.append(val_loss)

# plot_loss(loss_curve_train_dnn_2d, loss_curve_eval_dnn_2d)

hp_min = (X_train.Horsepower_scaled.min()   * std_hp)  + mean_hp
hp_max = (X_train.Horsepower_scaled.max()   * std_hp)  + mean_hp
dp_min = (X_train.Displacement_scaled.min() * std_dis) + mean_dis
dp_max = (X_train.Displacement_scaled.max() * std_dis) + mean_dis

x_surf, y_surf = np.meshgrid(np.linspace(hp_min, hp_max, 100), np.linspace(dp_min, dp_max, 100))

x_grid = pd.DataFrame(
    {
        'Horsepower':   (x_surf.ravel() - mean_hp)  / std_hp,
        'Displacement': (y_surf.ravel() - mean_dis) / std_dis,
    }
)

pred_y = generate_predictions(dnn_2d_model, data=torch.from_numpy(x_grid.values).view(-1,2).float()).numpy()
# fig = plt.figure(figsize=(20, 10))
#
# ax = fig.add_subplot(121, projection='3d')
# ax.scatter(
#     (X_train['Horsepower_scaled'] * std_hp) + mean_hp, (X_train['Displacement_scaled'] * std_dis) + mean_dis,
#     y_train,
#     c='green',
#     marker='o',
#     alpha=0.5
# )
# ax.plot_surface(x_surf, y_surf, pred_y.reshape(x_surf.shape), color='blue', alpha=0.5)
# ax.set_xlabel('Horsepower')
# ax.set_ylabel('Displacement')
# ax.set_zlabel('MPG')
# ax.view_init(8, -40)
#
# ax = fig.add_subplot(122, projection='3d')
# ax.scatter(
#     (X_train['Horsepower_scaled'] * std_hp) + mean_hp, (X_train['Displacement_scaled'] * std_dis) + mean_dis,
#     y_train,
#     c='green',
#     marker='o',
#     alpha=0.5
# )
# ax.plot_surface(x_surf, y_surf, pred_y.reshape(x_surf.shape), color='blue', alpha=0.5)
# ax.set_xlabel('Horsepower')
# ax.set_ylabel('Displacement')
# ax.set_zlabel('MPG')
# ax.view_init(8, 130)
# plt.show()

