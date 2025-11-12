import cv2
import matplotlib.pyplot as plt
import glob
import os
import matplotlib
import requests
import zipfile


def download_file(url, save_name):
    url = url
    if not os.path.exists(save_name):
        file = requests.get(url)
        open(save_name, "wb").write(file.content)


def unzip(zip_file=None):
    try:
        with zipfile.ZipFile(zip_file) as z:
            z.extractall("./")
            print("Extracted all")
    except:
        print("Invalid file")


download_file(
    'https://www.dropbox.com/s/28zfrza63dm571g/pretrained_inference.zip?dl=1',
    'pretrained_inference.zip'
)

unzip(zip_file='pretrained_inference.zip')


# Plot and visualize images in a 2x2 grid.
def visualize(result_dir):
    """
    Function accepts a list of images and plots
    them in either a 1x1 grid or 2x2 grid.
    """
    plt.figure(figsize=(15, 12))
    image_names = glob.glob(os.path.join(result_dir, '*.jpg'))
    if len(image_names) < 4:
        for i, image_name in enumerate(image_names):
            image = plt.imread(image_name)
            plt.subplot(1, 1, i+1)
            plt.imshow(image)
            plt.axis('off')
            break
    if len(image_names) >= 4:
        for i, image_name in enumerate(image_names):
            image = plt.imread(image_name)
            plt.subplot(2, 2, i+1)
            plt.imshow(image)
            plt.axis('off')
            if i == 3:
                break
    plt.tight_layout()
    plt.show()


from ultralytics import YOLO

model = YOLO('yolov8n.pt')

outputs = model.predict(source='pretrained_inference/images/image_2.jpg', save=True)

