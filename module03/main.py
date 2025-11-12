import numpy as np
import requests
import torchvision
import torch
import zipfile
import matplotlib.pyplot as plt
import glob as glob
import os
import ast
from PIL import Image
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


# Text formatting.
bold = "\033[1m"
end = "\033[0m"


def download_file(url, save_name):
    if not os.path.exists(save_name):

        response = requests.get(url)
        if response.status_code == 200:
            with open(save_name, 'wb') as file:
                file.write(response.content)
        else:
            print(f"Failed to download file from {url}. Status code: {response.status_code}")


def unzip(zip_file=None):
    try:
        with zipfile.ZipFile(zip_file) as z:
            z.extractall("./")
            print("Extracted all")
    except:
        print("Invalid file")


download_file(
    "https://raw.githubusercontent.com/Lasagne/Recipes/master/examples/resnet50/imagenet_classes.txt",
    "imagenet_classes.txt")

download_file("https://upload.wikimedia.org/wikipedia/commons/thumb/0/0f/Grosser_Panda.JPG/800px-Grosser_Panda.JPG",
              "panda_test_image.jpg")

all_modules = dir(torchvision.models)
skip = 0
common = ["detection", "get_model"]
# Navigate the torchvision.models namespace and display the available models.
for en, module in enumerate(all_modules):
    if module[0].islower():
        if skip == 0:
            # Handle special case for vision_transformer.
            if module == "vision_transformer":
                print(f"Model Family: {bold}{module}{end}")
                for mod in all_modules[en + 1 :]:
                    if "vit" in mod:
                        print(f"\t  |__ {mod}")
                        skip += 1

            # Handle special case for inception.
            elif module == "inception":
                print(f"Model Family: {bold}{module}{end}")
                for mod in all_modules[en + 1 :]:
                    if module in mod:
                        print(f"\t  |__ {mod}")
                        skip += 1

            # Handle special case for shufflenet.
            elif "shufflenet" in module:
                module = "shufflenet"
                print(f"Model Family: {bold}{module}{end}")
                for mod in all_modules[en + 1 :]:
                    if "shufflenet" in mod:
                        print(f"\t  |__ {mod}")
                        skip += 1

            # Handle special case for swin.
            elif "swin" in module:
                module = "swin_transformer"
                print(f"Model Family: {bold}{module}{end}")
                for mod in all_modules[en + 1 :]:
                    if ("swin" in mod) and (mod != "swin_transformer"):
                        print(f"\t  |__ {mod}")
                        skip += 1
                    elif mod == "swin_transformer":
                        skip += 1

            # General cases.
            else:
                if module not in common:
                    count = 0
                    for mod in all_modules[en + 1 :]:
                        if module in mod:
                            count += 1
                    if count > 1:
                        print(f"Model Family: {bold}{module}{end}")
                        for mod in all_modules[en + 1 :]:
                            if module in mod:
                                print(f"\t  |__ {mod}")
                                skip += 1

                else:
                    for mod in all_modules[en + 1 :]:
                        if module in mod:
                            skip += 1

        else:
            skip -= 1



image = plt.imread('panda_test_image.jpg')
# plt.imshow(image)
# plt.axis("off")
# plt.show()

# Specify the input image size based on the selected model.
IMG_SHAPE = (3, 224, 224)

# model_family = "convnex"
# model_name = "convnex_tiny"           # (3, 224, 224)
# model_name = "convnex_small"           # (3, 224, 224)
# model_name = "convnex_base"           # (3, 224, 224)
# model_name = "convnex_large"           # (3, 224, 224)

# model_family = "densenet"
# model_name = "DenseNet121"           # (3, 224, 224)
# model_name = "DenseNet161"           # (3, 224, 224)
# model_name = "DenseNet169"           # (3, 224, 224)
# model_name = "DenseNet201"           # (3, 224, 224)

# model_family = "EfficientNet"
# model_name   = "EfficientNetB0"      # (3, 224, 224)
# model_name   = "EfficientNetB1"      # (3, 240, 240)
# model_name   = "EfficientNetB2"      # (3, 260, 260)
# model_name   = "EfficientNetB3"      # (3, 300, 300)
# model_name   = "EfficientNetB4"      # (3, 380, 380)
# model_name   = "EfficientNetB5"      # (3, 456, 456)
# model_name   = "EfficientNetB6"      # (3, 528, 528)
# model_name   = "EfficientNetB7"      # (3, 600, 600)
# model_name   = "EfficientNet_v2_s"      # (3, 384, 384)
# model_name   = "EfficientNet_v2_m"      # (3, 480, 480)
# model_name   = "EfficientNet_v2_l"      # (3, 480, 480)

# model_family = "inception_v3"
# model_name   = "InceptionV3"         # (3, 299, 299)

# model_family = "mnasnet"
# model_name = "mnasnet0_5"           # (3, 224, 224)
# model_name = "mnasnet0_75"           # (3, 224, 224)
# model_name = "mnasnet1_0"           # (3, 224, 224)
# model_name = "mnasnet1_3"           # (3, 224, 224)

# model_family = "mobilenet"
# model_name   = "MobileNet"           # (3, 224, 224)
# model_family = "mobilenet_v2"
# model_name   = "MobileNetV2"         # (3, 224, 224)
# model_family = "mobilenet_v3"
# model_name   = "MobileNetV3"         # (3, 224, 224)
model_family = "mobilenet_v3"
model_name = "MobileNetV3Small"  # (3, 224, 224)
# model_name   = "MobileNetV3Large"    # (3, 224, 224)

# model_family = "regnet"
# model_name   = "regnet_x_16gf"        # (3, 224, 224)
# model_name   = "regnet_x_1_6gf"        # (3, 224, 224)
# model_name   = "regnet_x_32gf"        # (3, 224, 224)
# model_name   = "regnet_x_3_2gf"        # (3, 224, 224)
# model_name   = "regnet_x_400mf"        # (3, 224, 224)
# model_name   = "regnet_x_800mf"        # (3, 224, 224)
# model_name   = "regnet_x_8gf"        # (3, 224, 224)
# model_name   = "regnet_y_128gf"        # (3, 224, 224)
# model_name   = "regnet_y_16gf"        # (3, 224, 224)
# model_name   = "regnet_y_1_6gf"        # (3, 224, 224)
# model_name   = "regnet_y_32gf"        # (3, 224, 224)
# model_name   = "regnet_y_3_2gf"        # (3, 224, 224)
# model_name   = "regnet_y_400mf"        # (3, 224, 224)
# model_name   = "regnet_y_800mf"        # (3, 224, 224)
# model_name   = "regnet_y_8gf"        # (3, 224, 224)

# model_family = "resnet"
# model_name   = "ResNet101"           # (3, 224, 224)
# model_name   = "ResNet152"           # (3, 224, 224)
# model_name   = "resnet18"            # (3, 224, 224)
# model_name   = "resnet34"           # (3, 224, 224)
# model_name   = "resnet50"           # (3, 224, 224)
# model_name   = "wide_resnet101_2"            # (3, 224, 224)
# model_name   = "wide_resnet50_2"            # (3, 224, 224)

# model_family = "shufflenet"
# model_name   = "shufflenet_v2_x1_0"               # (3, 224, 224)
# model_name   = "shufflenet_v2_x1_5"               # (3, 224, 224)
# model_name   = "shufflenet_v2_x2_0"               # (3, 224, 224)

# model_family = "squeezenet"
# model_name   = "squeezenet1_0"               # (3, 224, 224)
# model_name   = "squeezenet1_1"               # (3, 224, 224)

# model_family = "swin_transformer"
# model_name   = "swin_s"               # (3, 224, 224)
# model_name   = "swin_t"               # (3, 224, 224)
# model_name   = "swin_v2_b"               # (3, 256, 256)
# model_name   = "swin_v2_s"               # (3, 256, 256)
# model_name   = "swin_v2_t"               # (3, 256, 256)

# model_family = "vgg"
# model_name   = "vgg11_bn"               # (3, 224, 224)
# model_name   = "vgg13"               # (3, 224, 224)
# model_name   = "vgg13_bn"               # (3, 256, 256)
# model_name   = "vgg16"               # (3, 256, 256)
# model_name   = "vgg16_bn"               # (3, 256, 256)
# model_name   = "vgg19"               # (3, 256, 256)
# model_name   = "vgg19_bn"               # (3, 256, 256)

# model_family = "vision_transformer"
# model_name   = "vit_b_16"            # (3, 224, 224)
# model_name   = "vit_b_32"            # (3, 224, 224)
# model_name   = "vit_h_14"            # (3, 518, 518)
# model_name   = "vit_l_16"            # (3, 224, 224)
# model_name   = "vit_l_32"            # (3, 224, 224)


def load_image(image_path):
    img = Image.open(image_path)

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    preprocess = weights.transforms

    img_transformed = preprocess(img)

    image_batch = torch.unsqueeze(img_transformed, axis=0)

    return image_batch


input = load_image(image_path='panda_test_image.jpg')
print("Shape: ", input.shape)
print("Data type: ", input.dtype)
print("Min pixel value: ", input.min().numpy())
print("Max pixel value: ", input.max().numpy())


def load_model():
    model = mobilenet_v3_small(weights="IMAGENET1K_V1")
    model.eval()

    return model


def generate_predictions(input, model, top_k=3):
    with open("imagenet_classes.txt") as f:
        whip = {en: line.strip() for en, line in enumerate(f.readlines())}

    preds = model(input)

    predictions = torch.softmax(preds, -1)

    sorted_predictions = np.argsort(predictions.detach().numpy())[0, -5:][::-1]

    print("Predicted")

    for num, pred in enumerate(sorted_predictions):
        print(f"Class Description: {bold}{whip[pred].split(',')[0]}{end} Score: {bold}{predictions[0][pred]*100:.2f}{end}")

    return preds


input = load_image(image_path="panda_test_image.jpg")

pretrained_model = load_model()

predictions = generate_predictions(
    input, pretrained_model, 5
)


