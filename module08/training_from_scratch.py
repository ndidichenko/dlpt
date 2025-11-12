import os
import random
from dataclasses import dataclass
from typing import Iterable

# To download and extract dataset.
from zipfile import ZipFile
from urllib.request import urlopen

import math
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.tensorboard import SummaryWriter

from torchinfo import summary
from torchmetrics.detection.mean_ap import MeanAveragePrecision

import albumentations as A
from albumentations.augmentations.transforms import Normalize
from albumentations.pytorch.transforms import ToTensorV2

def set_seeds():
    # fix random seeds
    SEED_VALUE = 42

    random.seed(SEED_VALUE)
    np.random.seed(SEED_VALUE)
    torch.manual_seed(SEED_VALUE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED_VALUE)
        torch.cuda.manual_seed_all(SEED_VALUE)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


set_seeds()


def download(path, url):
    with urlopen(url) as resp, open(path, "wb") as file:
        file.write(resp.read())
    return


def extract(zip_file_path, extraction_path):
    with ZipFile(zip_file_path) as zip_object:
        zip_object.extractall(path=extraction_path)
    return


def download_dataset(save_dir=None, url=None):
    """
    Hierarchy:
        .
        ├── Training_from_Scratch.ipynb
        ├── data-PennFudanPed                # This folder will be created before downloading the zip file
            ├── PennFudanPed.zip             # dataset in zip format
            └── PennFudanPed                 # After unzipping
                |___ PNGImages
                |___ train_anno.txt
                |___ valid_anno.txt
    """

    if not save_dir:
        save_dir = os.getcwd()

    # Dataset folder
    dataset_path = os.path.join(save_dir, "data-PennFudanPed")

    # Download zip file to this path.
    dataset_zip_path = os.path.join(dataset_path, "PennFudanPed.zip")

    # Path to data directory after unzip operation.
    DATA_DIR = os.path.join(dataset_path, "PennFudanPed")

    os.makedirs(dataset_path, exist_ok=True)

    # If dataset has not been downloaded yet.
    if not os.path.exists(dataset_zip_path):
        # Download zip file.
        print(f"Downloading and extracting dataset...")
        download(dataset_zip_path, url)
        extract(dataset_zip_path, dataset_path)
        print("Finished.")

    else:
        print("Dataset already downloaded.")
    return DATA_DIR


url = "https://www.dropbox.com/s/mnngpxz3bjeb31a/PennFudanPed.zip?dl=1"

DATA_DIR = download_dataset(url=url)


def download_model_scripts():

    URL = r"https://www.dropbox.com/s/uuvs7ouwnzqhhj9/OD_TrainingFromScratch_models_scripts.zip?dl=1"

    CURR_DIR = os.getcwd()
    ZIP_PATH = os.path.join(CURR_DIR, "OD_TrainingFromScratch_models_scripts.zip")


    # If ZIP doesn't exist.
    if not os.path.exists(ZIP_PATH):

        print(f"Downloading and extracting...")
        download(ZIP_PATH, URL)
        extract(ZIP_PATH, CURR_DIR)
        print("Finished.")

    else:
        print("Scripts and Model already downloaded.")

    return


download_model_scripts()


from detector import Detector
from dataset_loader import ListDataset, load_groundtruths
from encoder import DataEncoder
from detection_loss import OHEMLoss, SmoothL1Loss
from tensorboard_visualizer import TensorBoardVisualizer
from main import *


def draw_bbox(image, boxes, labels=None, color=(255, 0, 0), thickness=-1):

    for idx, box in enumerate(boxes):
        xmin = box[0]
        ymin = box[1]
        xmax = box[2]
        ymax = box[3]

        image = np.ascontiguousarray(image)
        image = cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, thickness)

        if labels:
            display_text = str(labels[idx])

            (text_width, text_height), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)

            cv2.rectangle(
                image,
                (xmin, ymin - int(0.9 * text_height)),
                (xmin + int(0.4 * text_width), ymin),
                color, thickness=-1
            )

            image = cv2.putText(
                image,
                display_text,
                (xmin, ymin - int(0.3 * text_height)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1,
            )

    return image


def visualize_data(root_dir, classes, filename="valid_anno.txt", rows=2, columns=3):
    fig, ax = plt.subplots(
        nrows=rows,
        ncols=columns,
        figsize=(20, 15),
    )

    image_paths, boxes, labels, num_samples = load_groundtruths(filepath=os.path.join(root_dir, filename))

    for idx, axis in enumerate(ax.flat):
        image_path = os.path.join(root_dir, image_paths[idx])
        orig_image = cv2.imread(image_path)[..., ::-1].astype(np.uint8)

        gt_boxes = np.asarray(boxes[idx], dtype=np.int32)

        gt_labels = labels[idx]
        gt_labels_cls = [classes[int(cls_idx)] for cls_idx in gt_labels]

        orig_image = draw_bbox(orig_image, gt_boxes, labels=gt_labels_cls, color=(0, 255, 0), thickness=2)

        axis.imshow(orig_image)
        axis.axis("off")

    plt.figtext(0.5, 0.99, "Ground-Truth", fontsize=25, color='g', ha ='center')

    plt.tight_layout(h_pad=4., w_pad=5)
    plt.show()

    return fig


classes = ("__background__", "person")

# To plot more images change `rows` and `columns` paramters.
visualize_data(DATA_DIR, classes, filename="valid_anno.txt", rows=2, columns=3);


@dataclass
class TrainingConfig:
    IMG_SIZE: Iterable[int] = (300, 300, 3)
    EPOCHS: int = 100
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    BACKBONE_MODEL = "resnet50"
    FPN_CHANNELS: int = 64
    NUM_ANCHORS: int = 4

    NEG2POS_RATIO: int = 9
    CLS_WEIGHTAGE: float = 0.5
    LOC_WEIGHTAGE: float = 15.0

    NMS_THRESHOLD: float = 0.3
    SCORE_THRESHOLD: float = 0.5

    root_log_dir: str = os.path.join("Logs_Checkpoints", "Model_logs")
    root_checkpoint_dit: str = os.path.join("Logs_Checkpoints", "Model_checkpoints")

    log_dir: str = "version_0"
    checkpoint_dir: str = "version_0"



@dataclass
class DataConfig:
    ROOT_DIR = DATA_DIR
    CLASSES: tuple = ("__background__", "person")
    train_annotations_file: str = "train_anno.txt"
    valid_annotations_file: str = "valid_anno.txt"

    BATCH_SIZE: int = 16

    NUM_WORKERS: int = 0



@dataclass
class OptimizerConfig:
    INIT_LEARNING_RATE: float = 5e-3
    MOMENTUM: float = 1e-5
    STEP_MILESTONE: Iterable[int] = (95,)
    GAMMA: float = 0.1



def get_augmentations(height = 300, width=300):
    train_transforms = [
        A.Resize(height=height, width=width, interpolation=4, always_apply=True),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            scale_limit=0.6,
            rotate_limit=0,
            shift_limit=0.1,
            p=0.5,
            border_mode=0,
            value=0,
        ),
        A.OneOf([A.CLAHE(p=1), A.RandomGamma(p=1),],p=0.5),
        A.OneOf([A.Blur(blur_limit=3, p=1), A.MotionBlur(blur_limit=3, p=1), A.GaussNoise(p=1)], p=0.5,),
        A.OneOf([A.RandomBrightnessContrast(p=1), A.HueSaturationValue(p=1)], p=0.5,),
        Normalize(),
        ToTensorV2()
    ]

    valid_transforms = [
        A.Resize(height=height, width=width, interpolation=4, always_apply=True),
        Normalize(),
        ToTensorV2()
    ]

    train_transforms = A.Compose(
        train_transforms,
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["category_ids"]),
    )

    valid_transforms = A.Compose(
        valid_transforms,
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["category_ids"]),
    )

    return train_transforms, valid_transforms


def get_loaders(data_config=DataConfig(), training_config=TrainingConfig()):
    ROOT_DIR = data_config.ROOT_DIR
    CLASSES = data_config.CLASSES
    IMG_SIZE = training_config.IMG_SIZE
    BATCH_SIZE = data_config.BATCH_SIZE
    NUM_WORKERS = data_config.NUM_WORKERS

    train_augmentations, valid_augmentations = get_augmentations(height=IMG_SIZE[0], width=IMG_SIZE[1])

    train_dataset = ListDataset(
        root_dir=ROOT_DIR,
        list_file=data_config.train_annotations_file,
        classes=CLASSES,
        input_size=IMG_SIZE,
        is_train=True,
        transform=train_augmentations,
    )

    valid_dataset = ListDataset(
        root_dir=ROOT_DIR,
        list_file=data_config.valid_annotations_file,
        classes=CLASSES,
        input_size=IMG_SIZE,
        is_train=False,
        transform=valid_augmentations,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=valid_dataset.collate_fn,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=valid_dataset.collate_fn,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    return train_loader, valid_loader



data_loader_config = DataConfig()
train_loader, valid_loader = get_loaders()

train_steps_per_epoch = len(train_loader)
val_steps_per_epoch = len(valid_loader)

print(f"\nNumber of Training steps per epoch: {train_steps_per_epoch}")
print(f"Number of Validation steps per epoch: {val_steps_per_epoch}\n")

for i, batch_sample in enumerate(train_loader):
    print(f"Train Data for 1st batch:")

    img_batch = torch.stack(batch_sample[0])
    boxes_raw = torch.cat(batch_sample[1])
    labels_raw = torch.cat(batch_sample[2])

    boxes_encoded = torch.stack(batch_sample[3])
    labels_encoded = torch.stack(batch_sample[4])

    print(f"Images shape: {img_batch.shape}")
    print(f"Batch Boxes (encoded) shape: {boxes_encoded.shape}")
    print(f"Batch Labels (encoded) shape: {labels_encoded.shape}\n")

    print(f"Raw Boxes for 1st batch shape: {boxes_raw.shape}")
    print(f"Raw Labels for 1st batch shape: {labels_raw.shape}\n")

    break



def setup_log_directory(training_config=TrainingConfig()):
    if os.path.isdir(training_config.root_log_dir):
        folder_numbers = [int(folder.replace("version_", "")) for folder in os.listdir(training_config.root_log_dir)]

        last_version_number = max(folder_numbers)

        version_name = f"version_{last_version_number + 1}"

    else:
        version_name = training_config.log_dir

    training_config.log_dir = os.path.join(training_config.log_dir, version_name)
    training_config.checkpoint_dir = os.path.join(training_config.root_checkpoint_dit, version_name)

    os.makedirs(training_config.log_dir, exist_ok=True)
    os.makedirs(training_config.checkpoint_dir, exist_ok=True)

    if torch.cuda.is_available():
        training_config.DEVICE="cuda"
    else:
        training_config.DEVICE="cpu"

    return training_config, version_name




