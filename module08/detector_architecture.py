import os
import requests
from zipfile import ZipFile

import cv2

import torch
import torchvision.transforms as T
from torchvision.models import resnet50
from torchinfo import summary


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


if not os.path.exists('models'):
    download_file(
        'https://www.dropbox.com/s/0x6xo687g3or23g/detector_nn_architecture.zip?dl=1',
        'detector_nn_architecture.zip'
    )

    unzip('detector_nn_architecture.zip')


resnet50_feature_extractor = resnet50(weights="DEFAULT")
print(summary(resnet50_feature_extractor, input_size=(1,3,300,300), device="cpu", row_settings=["var_names"]))

inputs = torch.rand((1,3,300,300))

x = resnet50_feature_extractor.conv1(inputs)
x = resnet50_feature_extractor.bn1(x)
x = resnet50_feature_extractor.relu(x)
x = resnet50_feature_extractor.maxpool(x)

layer1_output = resnet50_feature_extractor.layer1(x)
layer2_output = resnet50_feature_extractor.layer2(layer1_output)
layer3_output = resnet50_feature_extractor.layer3(layer2_output)
layer4_output = resnet50_feature_extractor.layer4(layer3_output)


print(layer2_output.shape)
print(layer3_output.shape)
print(layer4_output.shape)