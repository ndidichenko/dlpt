import torch
import requests
import zipfile
import matplotlib.pyplot as plt
import glob
import os
import ast
import numpy as np
from PIL import Image

def download_file(url, save_name):
    if not os.path.exists(save_name):
        file = requests.get(url)
        open(save_name, 'wb').write(file.content)


def unzip(zip_file=None):
    with zipfile.ZipFile(zip_file) as z:
        z.extractall("./")


# download_file(
#     "https://raw.githubusercontent.com/Lasagne/Recipes/master/examples/resnet50/imagenet_classes.txt",
#     "imagenet_classes.txt")
#
# download_file(
#     'https://www.dropbox.com/s/cprmbjb8l3olyiv/dataset_image_classification_cnn.zip?dl=1',
#     'dataset_image_classification_cnn.zip'
# )
#
# unzip(zip_file='dataset_image_classification_cnn.zip')

image_paths = glob.glob('dataset_image_classification_cnn/*.jpg')


def show_images():
    plt.figure(figsize=(20, 8))
    for idx, image_path in enumerate(image_paths):
        image = plt.imread(image_path)
        plt.subplot(1, 3, idx + 1)
        plt.imshow(image)
        plt.axis('off')
    plt.show()


# show_images()


from torchvision.models import resnet50, ResNet50_Weights

model = resnet50(weights='IMAGENET1K_V1')
model.eval()

with open('imagenet_classes.txt') as f:
    whip = {en:line.strip() for en, line in enumerate(f.readlines())}

for _, image_path in enumerate(image_paths):
    img = Image.open(image_path)
    weights = ResNet50_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()

    img_transformed = preprocess(img)
    image_batch = torch.unsqueeze(img_transformed, axis=0)

    predictions = model(image_batch)
    predictions = torch.softmax(predictions, -1)

    sorted_predictions = np.argsort(predictions.detach().numpy())[0, -5:][::-1]

    plt_image = plt.imread(image_path)
    plt.imshow(plt_image)
    plt.axis('off')
    plt.show()
    for num, pred in enumerate(sorted_predictions):
        print(f"Prediction {num}: {whip[pred].split(',')[0]}, {predictions[0][pred]*100:.2f}%")