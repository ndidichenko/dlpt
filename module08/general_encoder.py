import math
import numpy as np
import torch


class DataEncoder:
    def __init__(self, input_size=(300, 300), classes=("__background__", "person")):
        self.input_size = input_size
        self.anchor_boxes, self.aspect_ratios, self.scales = get_all_anchor_boxes(input_size=self.input_size)
        self.classes = classes

    def encode(self, boxes, classes):
        iou = compute_iou(src=boxes, dst=self.anchor_boxes)
        iou, ids = iou.max(dim=1)

        cls_targets = classes[ids]
        cls_targets[iou < 0.5] = -1
        cls_targets[iou < 0.3] =  0

        loc_targets = encode_boxes(boxes=boxes[ids], anchors=self.anchor_boxes)

        return loc_targets, cls_targets

    def get_num_anchors(self):
        return len(self.aspect_ratios) * len(self.scales)


def get_all_anchor_boxes(input_size, anchor_areas=None, aspect_ratios=None, scales=None):

    if anchor_areas is None:
        anchor_areas = [
            8 * 8,  # For feature_map size: 38x38
            16 * 16,  # For feature_map size: 19x19
            32 * 32,  # For feature_map size: 10x10
            64 * 64,  # For feature_map size: 5x5
            128 * 128,  # For feature_map size: 3x3
        ]  # p3 -> p7

    if aspect_ratios is None:
        aspect_ratios = [0.5, 1.0, 2.0]

    if scales is None:
        scales = [1, pow(2, 1 / 3.0), pow(2, 2 / 3.0)]

    num_fms = len(anchor_areas)
    fm_sizes = [math.ceil(input_size[0] / pow(2.0, i + 3)) for i in range(num_fms)]

    anchor_boxes = []

    for idx, fm_size in enumerate(fm_sizes):
        anchors = generate_anchors(anchor_areas[idx], aspect_ratios, scales)
        anchor_grid = generate_anchor_grid(input_size, fm_size, anchors)
        anchor_boxes.append(anchor_grid)

    anchor_boxes = torch.cat(anchor_boxes, dim=0)
    
    img_h, img_w = input_size

    # clip anchors to image area
    min_anchor_size = torch.tensor([0.0, 0.0, 0.0, 0.0])
    max_anchor_size = torch.tensor([img_w, img_h, img_w, img_h])

    # Clip anchor boxes size to be within image height and width
    # =============================================
    anchor_boxes = torch.clamp(anchor_boxes, min=min_anchor_size, max=max_anchor_size)
    # =============================================


    return anchor_boxes, aspect_ratios, scales


def generate_anchors(anchor_area, aspect_ratios, scales):
    anchors = []

    for scale in scales:
        for ratio in aspect_ratios:

            h = scale * (math.sqrt(anchor_area / ratio))  # h*w * h/w = sqrt(h**2)
            w = ratio * h  # w/h * h

            # Assume the anchor box is centered at origin (0, 0)
            # Get xmin, ymin, xmax, ymax of anchor box w.r.t origin (0, 0)
            box_w_half = w / 2
            box_h_half = h / 2

            x1 = 0.0 - box_w_half
            y1 = 0.0 - box_h_half

            x2 = 0.0 + box_w_half
            y2 = 0.0 + box_h_half

            anchors.append([x1, y1, x2, y2])

    return torch.tensor(anchors, dtype=torch.float)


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


def encode_boxes(boxes, anchors):
    anchors_wh = anchors[:, 2:] - anchors[:, :2]
    anchors_ctr = anchors[:, :2] + 0.5 * anchors_wh

    boxes_wh = boxes[:, 2:] - boxes[:, :2]
    boxes_ctr = boxes[:, :2] + 0.5 * boxes_wh

    encoded_xy = (boxes_ctr - anchors_ctr) / anchors_wh
    encoded_wh = torch.log(boxes_wh / anchors_wh)

    boxes = torch.cat([encoded_xy, encoded_wh], dim=1)

    return boxes


def compute_iou(src, dst):

    p1 = torch.maximum(dst[:, None, :2], src[:, :2])
    p2 = torch.minimum(dst[:, None, 2:], src[:, 2:])
    
    inter = torch.prod((p2 - p1 + 1).clamp(min=0), dim=2)

    src_area = torch.prod(src[:, 2:] - src[:, :2] + 1, dim=1)
    dst_area = torch.prod(dst[:, 2:] - dst[:, :2] + 1, dim=1)

    iou = torch.nan_to_num(inter / (dst_area[:, None] + src_area - inter))

    return iou



