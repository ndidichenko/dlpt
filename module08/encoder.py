import math
import numpy as np
import torch
from torchvision.ops import nms
import pandas as pd
from sklearn.cluster import KMeans


class DataEncoder:
    def __init__(self, input_size=(300, 300), classes=("__background__", "person")):
        self.input_size = input_size
        self.anchor_boxes = get_all_anchor_boxes(input_size=self.input_size)
        self.classes = classes


    def encode(self, boxes, classes):
        iou = compute_iou(src=boxes, dst=self.anchor_boxes)
        iou, ids = iou.max(dim=1)

        cls_targets = classes[ids]
        cls_targets[iou < 0.5] = -1
        cls_targets[iou < 0.3] =  0

        loc_targets = encode_boxes(boxes=boxes[ids], anchors=self.anchor_boxes)

        return loc_targets, cls_targets
  
    
    def decode(self,
               loc_pred,
               cls_pred,
               device,
               nms_threshold=0.5,
               score_threshold=0.5,
               max_dets=100,
             ):
        

        input_h, input_w = self.input_size[:2]
        
        min_size_clamp = torch.tensor([0.,0.,0.,0.], device=device)
        max_size_clamp = torch.tensor([input_w, input_h, input_w, input_h], device=device)


        self.anchor_boxes = self.anchor_boxes.to(device)

        # loc_pred shape: [#anchors, 4], # cls_pred shape: [#anchors, #num_classes]
        pred_boxes = decode_boxes(deltas=loc_pred, anchors=self.anchor_boxes) #shape: [#anchors, 4]

        pred_boxes = torch.clamp(pred_boxes, min=min_size_clamp, max=max_size_clamp)

        pred_confs = cls_pred.softmax(dim=1) #shape: [#anchors, #num_classes]

        # Perform Argmax
        max_conf_score, conf_argmax = pred_confs.max(dim=1, keepdim=True) #shape: [#anchors, 1]

        # Combined Tensor: shape [#anchors ,6].
        # 6: [xmin, ymin, xmax, ymax, conf_score, class_id]
        combined_tensor = torch.cat([pred_boxes, max_conf_score, conf_argmax], dim=1)

        # Store final boxes that needs to be retained.
        chosen_boxes = []

        for cls_idx, cls_name in enumerate(self.classes):

            if cls_name == "__background__":
                continue

            # Get current class ID from comnined_tensor
            class_ids = torch.where(combined_tensor[:,5].int() == cls_idx)[0]

            class_tensor = combined_tensor[class_ids] #shape: [#class_ids, 6]
            class_boxes = class_tensor[:,:4]
            class_conf = class_tensor[:,4]

            keep = nms(boxes=class_boxes, scores=class_conf, iou_threshold=nms_threshold)

            filtered_ids = torch.where(class_conf[keep] > score_threshold)[0]

            # Final boxes and conf. scores to be retained for the current class
            # after NMS.
            # The number of final boxes is constrained by max_dets.
            final_box_data = class_tensor[keep][filtered_ids][:max_dets]

            chosen_boxes.append(final_box_data)


        return torch.cat(chosen_boxes)

    
    def get_total_anchors(self):
            return self.anchor_boxes.shape[0]   


def get_kmeans_anchors():

    # Get train_boxes info and create height and width columns
    train_boxes_info = pd.read_csv("train_boxes.csv")
    train_boxes_info["width"] = train_boxes_info["xmax"] - train_boxes_info["xmin"]
    train_boxes_info["height"] = train_boxes_info["ymax"] - train_boxes_info["ymin"]

    # Create cluster centers for widths and heights using KMeans
    # n_clusters=20 since we wish to have 4 anchors per feature maps and we have a total of 5 feature maps.
    kmeans = KMeans(n_clusters=20, n_init="auto", random_state=42)
    data = np.stack([train_boxes_info["width"], train_boxes_info["height"]], axis=1)
    kmeans.fit(data)
    centroids = kmeans.cluster_centers_

    # Width and height of clusters generated using KMeans
    # Sort the clusters based on area and split it across the 5 feature maps.
    centroid_areas = centroids[:, 0] * centroids[:, 1]
    args_centroid_areas = np.argsort(centroid_areas)
    kmeans_W_H = np.array_split(centroids[args_centroid_areas], 5)

    # Assume the anchor box is centered at origin (0, 0)
    # Get xmin, ymin, xmax, ymax of anchor box w.r.t origin (0, 0)
    anchors_W_H = np.concatenate(kmeans_W_H, axis=0)
    anchor_W_H_half = anchors_W_H / 2  # Shape: [Num_anchors, 2]

    # x1: 0 - anchor_W_H_half[:, 0]
    # y1: 0 - anchor_W_H_half[:, 1]
    # x2: 0 + anchor_W_H_half[:, 0]
    # y2: 0 + anchor_W_H_half[:, 1]

    anchors = np.concatenate([0.0 - anchor_W_H_half, 0.0 + anchor_W_H_half], axis=1)
    anchors = np.array(np.array_split(anchors, 5))

    return torch.from_numpy(anchors).float()



def generate_anchor_grid(input_size, fm_size, anchors):
    img_h, img_w = input_size

    grid_h = math.ceil(img_h / fm_size)
    grid_w = math.ceil(img_w / fm_size)

    grid_h_coords = torch.arange(0, fm_size, dtype=torch.float) * grid_h + grid_h / 2
    grid_w_coords = torch.arange(0, fm_size, dtype=torch.float) * grid_w + grid_w / 2

    # Create a numpy-like cartesian meshgrid.
    x, y = torch.meshgrid(grid_w_coords, grid_h_coords, indexing="xy")

    xyxy = torch.stack([x, y, x, y], dim=2)
    anchors = anchors.reshape(-1, 1, 1, 4)
    boxes = (xyxy + anchors).permute(1, 2, 0, 3).reshape(-1,4)

    return boxes



def get_all_anchor_boxes(input_size=(300, 300)):

    kmeans_anchors = get_kmeans_anchors()
    num_fms = len(kmeans_anchors)

    # =============================================
    img_h, img_w = input_size
    min_anchor_size = torch.tensor([0.0, 0.0, 0.0, 0.0])
    max_anchor_size = torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float)
    # =============================================

    fm_sizes = [math.ceil(input_size[0] / pow(2.0, i + 3)) for i in range(num_fms)]
    anchor_boxes = []

    for idx, fm_size in enumerate(fm_sizes):
        anchors = kmeans_anchors[idx]
        anchor_grid = generate_anchor_grid(input_size, fm_size, anchors)
        anchor_boxes.append(anchor_grid)

    anchor_boxes = torch.cat(anchor_boxes, dim=0)

    # Clip anchor boxes size to be within image height and width
    # =============================================
    anchor_boxes = torch.clamp(anchor_boxes, min=min_anchor_size, max=max_anchor_size)
    # =============================================

    return anchor_boxes


def compute_iou(src, dst):
    p1 = torch.maximum(dst[:, None, :2], src[:, :2])
    p2 = torch.minimum(dst[:, None, 2:], src[:, 2:])
    
    inter = torch.prod((p2 - p1 + 1).clamp(min=0), dim=2)

    src_area = torch.prod(src[:, 2:] - src[:, :2] + 1, dim=1)
    dst_area = torch.prod(dst[:, 2:] - dst[:, :2] + 1, dim=1)

    iou = torch.nan_to_num(inter / (dst_area[:, None] + src_area - inter))

    return iou


def encode_boxes(boxes, anchors):
    anchors_wh = anchors[:, 2:] - anchors[:, :2] + 1.
    anchors_ctr = anchors[:, :2] + 0.5 * anchors_wh

    boxes_wh = boxes[:, 2:] - boxes[:, :2] + 1.
    boxes_ctr = boxes[:, :2] + 0.5 * boxes_wh

    encoded_xy = (boxes_ctr - anchors_ctr) / anchors_wh
    encoded_wh = torch.log(boxes_wh / anchors_wh)

    boxes = torch.cat([encoded_xy, encoded_wh], dim=1)

    return boxes


def decode_boxes(deltas, anchors):
    anchors_wh = anchors[:, 2:] - anchors[:, :2] + 1.
    anchors_ctr = anchors[:, :2] + 0.5 * anchors_wh

    pred_boxes_ctr = deltas[:,:2] * anchors_wh + anchors_ctr
    pred_boxes_wh = deltas[:,2:].exp() * anchors_wh

    pred_xmin_ymin = pred_boxes_ctr - 0.5*pred_boxes_wh
    pred_xmax_ymax = pred_xmin_ymin + pred_boxes_wh -1.

    return torch.cat([pred_xmin_ymin, pred_xmax_ymax], dim=1)