import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter

import urllib
import cv2

logdir = "logs"


experiment = "learning"

log_dir = os.path.join(logdir, experiment)

tb_writer = SummaryWriter(
    log_dir = log_dir,
    comment="Learning How to use TensorBoard in PyTorch"
)

train_accuracy_tag = 'accuracy/train'
validation_accuracy_tag = 'accuracy/validation'
train_loss_tag = 'loss/train'
validation_loss_tag = 'loss/validation'


def dummy_accuracy_generator(iter, iter_divide_by=1):
    return 1 - np.exp(-(iter / iter_divide_by + np.random.random()))

def dummy_loss_generator(iter, iter_divide_by=1):
    return np.exp(-(iter / iter_divide_by + np.random.random()))


num_iterations = 50

for itr in range(num_iterations):
    tb_writer.add_scalar(
        tag=train_accuracy_tag,
        scalar_value=dummy_accuracy_generator(itr, 2),
        global_step=itr,
    )
    tb_writer.add_scalar(
        tag=validation_accuracy_tag,
        scalar_value=dummy_accuracy_generator(itr, 3),
        global_step=itr,
    )
    tb_writer.add_scalar(
        tag=train_loss_tag,
        scalar_value=dummy_loss_generator(itr, 2),
        global_step=itr,
    )
    tb_writer.add_scalar(
        tag=validation_loss_tag,
        scalar_value=dummy_loss_generator(itr, 3),
        global_step=itr,
    )



accuracy_tag = 'Accuracy'
loss_tag = 'Loss'

"""
dic = {
    "Train": train loss for "Loss" tag, train accuracy for "Accuracy" tag
    "Validation": validation loss for "Loss" tag, validation accuracy for "Accuracy" tag
}
"""

for itr in range(num_iterations):
    tb_writer.add_scalars(main_tag=accuracy_tag,
                          tag_scalar_dict={
                              "Train": dummy_accuracy_generator(itr, 2),
                              "Validation": dummy_accuracy_generator(itr, 3)
                          },
                          global_step=itr)
    tb_writer.add_scalars(main_tag=loss_tag,
                            tag_scalar_dict={
                                "Train": dummy_loss_generator(itr, 2),
                                "Validation": dummy_loss_generator(itr, 3)
                            },
                            global_step=itr)


image_urls = [
    'https://farm7.staticflickr.com/6073/6032446158_85fa667cd2_z.jpg',
    'https://farm9.staticflickr.com/8538/8678472399_886f8eabec_z.jpg',
    'https://farm6.staticflickr.com/5485/10028794463_d8cbb38932_z.jpg',
    'https://farm4.staticflickr.com/3057/2475401198_0a342a907e_z.jpg'
]

for i in range(len(image_urls)):
    urllib.request.urlretrieve(image_urls[i], "img{}.jpg".format(i + 1))

num_images = 4

images = []
for i in range(num_images):
    img = cv2.imread('img{}.jpg'.format(i + 1))
    img = img[..., ::-1]
    images.append(img)

print(images[0].shape)
image_tag = "add_image"

for itr in range(num_images):
    tb_writer.add_image(
        tag=image_tag,
        img_tensor=images[itr],
        global_step=itr,
        dataformats='HWC'
    )


histogram_tag = 'Image Histograms'

for itr in range(num_images):
    x = np.random.random(1000)
    tb_writer.add_histogram(tag=histogram_tag,
                            values=images[itr],
                            global_step=itr,)



num_classes = 5
last_epoch = 50
sample_count = 1000

for i in range(num_classes):
    pr_curves_tag = "class {}".format(i)
    labels = np.random.randint(2, size=sample_count)
    predictions = np.random.rand(sample_count)
    tb_writer.add_pr_curve(
        tag=pr_curves_tag,
        labels=labels,
        predictions=predictions,
        global_step=last_epoch
    )


resized_images = []
feature_vectors = []

for img in images:
    resized_img = cv2.resize(img, (100, 100))
    resized_img = np.moveaxis(resized_img, -1, 0)
    feature_vector = np.reshape(resized_img, (-1))
    feature_vectors.append(feature_vector)
    resized_images.append(resized_img)

feature_vectors = np.array(feature_vectors)
resized_images = np.array(resized_images)

resized_images = torch.from_numpy(resized_images)
feature_vectors = torch.from_numpy(feature_vectors)

labels = ['class 0', 'class 0', 'class 1', 'class 1']

embedding_tag = 'Embeddings'
last_epoch = 50

tb_writer.add_embedding(
    mat=feature_vectors,
    metadata=labels,
    label_img=resized_images,
    global_step=last_epoch,
    tag=embedding_tag
)


class MediumModel(nn.Module):
    def __init__(self):
        super().__init__()

        self._body = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5),
            nn.ReLU(inplace=True),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(0.2)
        )

        self._head = nn.Sequential(
            nn.Linear(in_features=64 * 22 * 22, out_features=1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(in_features=1024, out_features=512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(in_features=512, out_features=5)
        )

    def forward(self, x):
        x = self._body(x)
        x = torch.flatten(x, 1)
        x = self._head(x)
        return x


model = MediumModel()
inputs = resized_images.to(torch.float32)
tb_writer.add_graph(model=model,
                     input_to_model=inputs)

