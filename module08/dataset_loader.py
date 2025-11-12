import os
import cv2
import random

# Necessary Augmentations.
import albumentations as A
from albumentations.augmentations.transforms import Normalize
from albumentations.pytorch.transforms import ToTensorV2

import torch
from encoder import DataEncoder
from torch.utils.data import Dataset


class ListDataset(Dataset):
    def __init__(
        self,
        root_dir,
        list_file,
        classes,
        transform=None,
        is_train=True,
        input_size=(300, 300, 3),
    ):
        self.root_dir = os.path.expanduser(root_dir)
        self.list_file = list_file
        self.classes = classes
        self.transform = transform
        self.input_size = input_size
        self.is_train = is_train
        self.encoder = DataEncoder(self.input_size[:2], self.classes)

        self.list_file_path = os.path.join(self.root_dir, self.list_file)
        self.image_paths, self.boxes, self.labels, self.num_samples = load_groundtruths(filepath=self.list_file_path, shuffle=True)

    def __len__(self):
        # Get size of the Dataloader.
        return self.num_samples


    def __getitem__(self, idx):

        image_path = self.image_paths[idx]
        indexed_boxes = self.boxes[idx]
        indexed_labels = self.labels[idx]
        
        img = cv2.cvtColor(cv2.imread(os.path.join(self.root_dir,image_path)), cv2.COLOR_BGR2RGB)

        if self.transform:
            transformed = self.transform(image=img, bboxes=indexed_boxes, category_ids=indexed_labels)

            transformed_img    = transformed["image"]
            transformed_boxes  = transformed["bboxes"]
            transformed_labels = transformed["category_ids"]

        else:
            common_transforms = A.Compose(
                                    [A.Resize(height=self.input_size[0], width=self.input_size[1], interpolation=4, always_apply=True),
                                    Normalize(always_apply=True),
                                    ToTensorV2()],
                                    bbox_params=A.BboxParams(format="pascal_voc", label_fields=["category_ids"])
                                    )
            
            transformed = common_transforms(image=img, bboxes=indexed_boxes, category_ids=indexed_labels)

            transformed_img    = transformed["image"]
            transformed_boxes  = transformed["bboxes"]
            transformed_labels = transformed["category_ids"]

        transformed_boxes = torch.tensor(transformed_boxes, dtype=torch.float)
        transformed_labels = torch.tensor(transformed_labels, dtype=torch.int)

        # ===========================================================
        # Generate Encoded bounding boxes and labels
        # ===========================================================
        
        encoded_boxes, encoded_labels = self.encoder.encode(transformed_boxes, transformed_labels)

        return transformed_img, transformed_boxes, transformed_labels, encoded_boxes, encoded_labels
    
    
    def collate_fn(self, batch):        
        return list(zip(*batch))



def load_groundtruths(filepath="valid_anno.txt", shuffle=True):
    image_paths = []
    boxes = []
    labels = []

    with open(filepath) as f:
        lines = f.readlines()
        num_samples = len(lines)

    total_boxes = 0

    for line in lines:
        splited = line.strip().split()
        image_paths.append(splited[0])
        num_boxes = (len(splited) - 1) // 5
        total_boxes += num_boxes

        box = []
        label = []

        for i in range(num_boxes):
            xmin = splited[1 + 5 * i]
            ymin = splited[2 + 5 * i]
            xmax = splited[3 + 5 * i]
            ymax = splited[4 + 5 * i]
            class_label = int(splited[5 + 5 * i])
            box.append([float(xmin), float(ymin), float(xmax), float(ymax)])
            label.append(class_label)

        boxes.append(box)
        labels.append(label)

    print(f"Total {num_samples} images and {total_boxes} boxes loaded from: {os.path.relpath(filepath, os.getcwd())}")

    # Shuffle or Sort
    if shuffle:
        temp = list(zip(image_paths, boxes, labels))
        random.shuffle(temp)
        image_paths, boxes, labels = zip(*temp)

        image_paths = list(image_paths)
        boxes = list(boxes)
        labels = list(labels)
    else:
        image_paths, boxes, labels = zip(*sorted(zip(image_paths, boxes, labels)))
        image_paths = list(image_paths)
        boxes = list(boxes)
        labels = list(labels)

    return image_paths, boxes, labels, num_samples
