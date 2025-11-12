import os
import requests
from zipfile import ZipFile

import torch
import numpy as np


def download_file(url, save_name):
    """
    "Download and save the file."

    arguments:
    url (str): URL path of the file.
    save_name: (str): file path to save the downloaded file.
    """
    file = requests.get(url)
    open(save_name, 'wb').write(file.content)
    print(f"Downloaded {save_name}...")
    return


def unzip(zip_file_path=None):
    """
    "Unzip the file"

    arguments:
    zip_file_path (str): The zipped file path

    """
    try:
        with ZipFile(zip_file_path) as z:
            z.extractall("./")
            print(f"Extracted {zip_file_path}...\n")
    except:
        print("Invalid file")

    return


if not os.path.exists('./decode_nms.zip'):
    download_file(
        'https://www.dropbox.com/s/3qnxkjcn5oh8fyv/decode_nms.zip?dl=1',
        'decode_nms.zip'
    )

    unzip('decode_nms.zip')



import glob
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import matplotlib.pyplot as plt
import cv2

import torch
import torchvision.transforms as T
from torchinfo import summary

from encoder import DataEncoder
from detector import Detector

import matplotlib
matplotlib.rcParams['figure.figsize'] = (10, 10)


@dataclass
class Model_Config:
    IMG_SIZE: Iterable[int] = (300, 300, 3)

    BACKBONE_MODEL = "resnet50" # resnet18, resnet50
    FPN_CHANNELS: int = 64 # Number of output channels from the FPN.
    NUM_ANCHORS: int = 4 # Number of anchors

    CLASSES: tuple = ("__background__", "person")

    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True

        DEVICE: str = "cuda"

    else:
        DEVICE: str = "cpu"



