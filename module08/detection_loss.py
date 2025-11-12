import torch
import torch.nn as nn


class SmoothL1Loss(nn.Module):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.loc_loss_fn = nn.SmoothL1Loss(reduction="none")

    def forward(self, loc_preds, loc_targets, cls_targets):
        '''Compute loss between (loc_preds, loc_targets) and (cls_preds, cls_targets).

        Args:
          loc_preds: (tensor) predicted locations, sized [batch_size, #anchors, 4].
          loc_targets: (tensor) encoded target locations, sized [batch_size, #anchors, 4].
          cls_targets: (tensor) encoded target labels, sized [batch_size, #anchors].

        loss:
          (tensor) loss = SmoothL1Loss(loc_preds, loc_targets).
        '''

        ################################################################
        # loc_loss
        ################################################################

        cls_targets = cls_targets.long()
        pos = cls_targets > 0  # [N,#anchors]
        num_pos = pos.sum() # Scalar

        mask = pos.unsqueeze(dim=2).expand_as(loc_preds)  # [N,#anchors,4]
        masked_loc_preds = loc_preds[mask].view(-1, 4)  # [num_pos,4]
        masked_loc_targets = loc_targets[mask].view(-1, 4)  # [num_pos,4]

        loc_loss = self.loc_loss_fn(masked_loc_preds, masked_loc_targets)
        loc_loss = torch.nan_to_num(loc_loss.sum() / num_pos.float())

        return loc_loss
    

class OHEMLoss(nn.Module):
    def __init__(self, num_classes=2, neg2pos_ratio=3, **kwargs):
        super().__init__(**kwargs)

        self.num_classes = num_classes
        self.negpos_ratio = neg2pos_ratio
        self.cls_loss_fn = nn.CrossEntropyLoss(ignore_index=-1, reduction="none")

    def forward(self, cls_preds, cls_targets):
        '''Compute loss between (loc_preds, loc_targets) and (cls_preds, cls_targets).

        Args:
          cls_preds: (tensor) predicted class confidences, sized [batch_size, #anchors, #classes].
          cls_targets: (tensor) encoded target labels, sized [batch_size, #anchors].

        loss:
          (tensor) loss = OHEMLoss(cls_preds, cls_targets).
        '''

        ################################################################
        # cls_loss
        ################################################################

        cls_targets = cls_targets.long()
        pos = cls_targets > 0  # [N, #anchors]
        num_pos_per_image_batch = pos.sum(dim=1, keepdim=True) # [N, 1]
        total_pos = num_pos_per_image_batch.sum().float().clamp(min=1.0) # Scalar

        cls_preds_reshaped = cls_preds.permute(dims=(0,2,1)) #[N, #classes, #anchors]
        cls_loss = self.cls_loss_fn(cls_preds_reshaped, cls_targets)  # [N, #anchors]

        pos_cls_loss = cls_loss[pos] # [#total_positives, ]
        cls_loss[pos] = 0

        _, loss_idx = cls_loss.sort(dim=1, descending=True) # [N, #anchors]

        _, idx_rank = loss_idx.sort(dim=1) # [N, #anchors]

        num_neg_per_image_batch = torch.clamp(self.negpos_ratio * num_pos_per_image_batch, min=1, max=pos.shape[1] - 1) # [N, 1]

        neg = idx_rank < num_neg_per_image_batch.expand_as(idx_rank) # [N, #anchors]
        neg_cls_loss = cls_loss[neg]  # [#total_negatives, ]

        cls_loss = (pos_cls_loss.sum() + neg_cls_loss.sum()) / total_pos


        return cls_loss
