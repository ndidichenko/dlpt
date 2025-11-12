import requests
import zipfile
import os
import glob
import cv2
import matplotlib.pyplot as plt
import random


def download_file(url, save_name):
    url = url
    if not os.path.exists(save_name):
        file = requests.get(url)
        open(save_name, 'wb').write(file.content)


def unzip(zip_file=None):
    try:
        with zipfile.ZipFile(zip_file) as z:
            z.extractall("./")
            print("Extracted all")
    except:
        print("Invalid file")


    download_file(
        'https://www.dropbox.com/s/9qq0hw3203aggma/aquarium_dataset.zip?dl=1',
        'aquarium_dataset.zip'
    )

unzip(zip_file='aquarium_dataset.zip')

classes = [
    'fish',
    'jellyfish',
    'penguin',
    'puffin',
    'shark',
    'starfish',
    'stingray'
]

colors = [
    (255, 0, 0),
    (239, 245, 2),
    (27, 36, 245),
    (90, 232, 98),
    (237, 46, 244),
    (251, 255, 244),
    (244, 156, 0)
]


# Function to convert bounding boxes in YOLO format to xmin, ymin, xmax, ymax.
def yolo2bbox(bboxes):
    xmin, ymin = bboxes[0]-bboxes[2]/2, bboxes[1]-bboxes[3]/2
    xmax, ymax = bboxes[0]+bboxes[2]/2, bboxes[1]+bboxes[3]/2
    return xmin, ymin, xmax, ymax


def plot_box(image, bboxes, labels):
    # Need the image height and width to denormalize
    # the bounding box coordinates
    h, w, _ = image.shape
    for box_num, box in enumerate(bboxes):
        x1, y1, x2, y2 = yolo2bbox(box)
        # Denormalize the coordinates.
        xmin = int(x1*w)
        ymin = int(y1*h)
        xmax = int(x2*w)
        ymax = int(y2*h)

        thickness = max(2, int(w/275))

        cv2.rectangle(
            image,
            (xmin, ymin), (xmax, ymax),
            color=colors[int(labels[box_num])][::-1],
            thickness=thickness
        )
        cv2.putText(
            image,
            text=classes[int(labels[box_num])],
            org=(xmin, ymin-5),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1.5,
            color=colors[int(labels[box_num])][::-1],
            thickness=2,
            lineType=cv2.LINE_AA
        )
    return image


# Function to plot images with the bounding boxes.
def plot(image_paths, label_paths, num_samples):
    all_images = []
    all_images.extend(glob.glob(image_paths+'/*.jpg'))
    all_images.extend(glob.glob(image_paths+'/*.JPG'))

    all_images.sort()

    num_images = len(all_images)

    plt.figure(figsize=(15, 12))
    for i in range(num_samples):
        j = random.randint(0,num_images-1)
        image_name = all_images[j]
        image_name = '.'.join(image_name.split(os.path.sep)[-1].split('.')[:-1])
        image = cv2.imread(all_images[j])
        with open(os.path.join(label_paths, image_name+'.txt'), 'r') as f:
            bboxes = []
            labels = []
            label_lines = f.readlines()
            for label_line in label_lines:
                label = label_line[0]
                bbox_string = label_line[2:]
                x_c, y_c, w, h = bbox_string.split(' ')
                x_c = float(x_c)
                y_c = float(y_c)
                w = float(w)
                h = float(h)
                bboxes.append([x_c, y_c, w, h])
                labels.append(label)
        result_image = plot_box(image, bboxes, labels)
        plt.subplot(2, 2, i+1)
        plt.imshow(result_image[:, :, ::-1])
        plt.axis('off')
    plt.subplots_adjust(wspace=1)
    plt.tight_layout()
    plt.show()


plot(
    image_paths='aquarium_dataset/train/images/',
    label_paths='aquarium_dataset/train/labels/',
    num_samples=4,
)


cwd = os.getcwd()
print(cwd)


import yaml

attr = {
    'path': cwd + '/aquarium_dataset',
    'train': 'train/images',
    'val': 'valid/images',
    'test': 'test/images',

    'names': {
        0: 'fish',
        1: 'jellyfish',
        2: 'penguin',
        3: 'puffin',
        4: 'shark',
        5: 'starfish',
        6: 'stingray'
    }
}

with open('aquarium.yaml', 'w') as f:
    yaml.dump(attr, f)

EPOCHS = 30
