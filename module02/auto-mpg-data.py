import math
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import random

from numpy import loadtxt
from zipfile import ZipFile, BadZipFile
import seaborn as sns
import pandas as pd
import requests

plt.rcParams["figure.figsize"] = (15, 8)
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 14

def download_file(url, save_name):
    response = requests.get(url, stream=True)
    with open(save_name, 'wb') as file:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                file.write(chunk)
    print(f"Downloaded: {save_name}")

def unzip(zip_file_path):
    try:
        with ZipFile(zip_file_path, 'r') as z:
            z.extractall('./')
            print(f"Extracted: {os.path.splitext(zip_file_path)[0]}\n")
    except FileNotFoundError:
        print("File not found")

    return

URL = r"https://www.dropbox.com/scl/fi/dthi5o1822ayfb6wkqhnz/data_auto_mpg.zip?rlkey=hbyo3ndrdbissft57yt89wmak&dl=1"
archive_name = "data_auto_mpg"
zip_name = f"./{archive_name}.zip"

if not os.path.exists(archive_name):
    download_file(URL, zip_name)
    unzip(zip_name)

column_names = [
    "MPG",
    "Cylinders",
    "Displacement",
    "Horsepower",
    "Weight",
    "Acceleration",
    "Model Year",
    "Origin"
]

raw_dataset = pd.read_csv(
    os.path.join(archive_name, "./auto-mpg.data"),
    names=column_names,
    na_values="?",
    comment="\t",
    sep=" ",
    skipinitialspace=True
)

dataset =raw_dataset.copy()
dataset.tail()

dataset = dataset.dropna()

# plt.figure(figsize=(12, 8))
# sns.heatmap(dataset.corr(), cmap=plt.cm.Greens, annot=True)
# plt.title("Relationship between the features of the data", fontsize=13)
# plt.show()

# sns.pairplot(dataset[['MPG', 'Horsepower', 'Displacement', 'Weight']], diag_kind='kde')
# plt.show()

train_dataset = dataset.sample(frac=0.8, random_state=42)
test_dataset = dataset.drop(train_dataset.index)

X_train = train_dataset.copy()
X_test = test_dataset.copy()

y_train = X_train.pop('MPG')
y_test = X_test.pop('MPG')

X_train_stats = X_train.describe()

hp = np.array(X_train['Horsepower'])
mean = np.mean(hp)
std = np.std(hp)

print(f'Mean: {mean}')
print(f"Std: {std}")
print(f"Count: {hp.shape[0]}")
