import torch
import torch.nn as nn
import torch_scatter
import torch_cluster

from models.losses import build_criteria
from models.utils.structure import Point
from models.utils import offset2batch
from .builder import MODELS, build_model

from models.modules import PointModel, PointSequential
import spconv.pytorch as spconv

import torch.distributed as dist
from tqdm import tqdm
import pointops

@MODELS.register_module()
class DefaultSegmentor(nn.Module):
    def __init__(self, backbone=None, criteria=None):
        super().__init__()
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)

    def forward(self, input_dict):
        if "condition" in input_dict.keys():
            # PPT (https://arxiv.org/abs/2308.09718)
            # currently, only support one batch one condition
            input_dict["condition"] = input_dict["condition"][0]
        seg_logits = self.backbone(input_dict)
        # train
        if self.training:
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss)
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss, seg_logits=seg_logits)
        # test
        else:
            return dict(seg_logits=seg_logits)


@MODELS.register_module()
class DefaultSegmentorV2(nn.Module):
    def __init__(
        self,
        num_classes,
        backbone_out_channels,
        backbone=None,
        criteria=None,
        freeze_backbone=False,
    ):
        super().__init__()
        self.seg_head = (
            nn.Linear(backbone_out_channels, num_classes)
            if num_classes > 0
            else nn.Identity()
        )
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)
        self.freeze_backbone = freeze_backbone
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, input_dict, return_point=False):
        point = Point(input_dict)
        point = self.backbone(point)
        # Backbone added after v1.5.0 return Point instead of feat and use DefaultSegmentorV2
        # TODO: remove this part after make all backbone return Point only.
        if isinstance(point, Point):
            while "pooling_parent" in point.keys():
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                # parent.feat = point.feat[inverse]
                point = parent
            feat = point.feat
        else:
            feat = point
        seg_logits = self.seg_head(feat)
        return_dict = dict()
        if return_point:
            # PCA evaluator parse feat and coord in point
            return_dict["point"] = point
        # train
        if self.training:
            loss = self.criteria(seg_logits, input_dict["segment"])
            return_dict["loss"] = loss
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return_dict["loss"] = loss
            return_dict["seg_logits"] = seg_logits
        # test
        else:
            return_dict["seg_logits"] = seg_logits
        return return_dict

@MODELS.register_module()
class MultiHeadSegmentor(nn.Module):
    """Shared backbone with one linear segmentation head per dataset.

    Every point carries a head id in ``input_dict["head"]`` (added by the
    ``AddHeadId`` transform), so mixed batches and Mix3D-style merged scenes
    are supported. Training: each head's criteria see only its own points.
    Eval/test: logits come from ``eval_head`` if given, else from the head of
    the first point (eval loaders hold a single dataset).
    """

    def __init__(
        self,
        num_classes,
        backbone_out_channels,
        backbone=None,
        criteria=None,
        head_loss_weights=None,
        eval_head=None,
    ):
        super().__init__()
        self.num_classes = list(num_classes)
        self.seg_heads = nn.ModuleList(
            [nn.Linear(backbone_out_channels, n) for n in self.num_classes]
        )
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)
        self.head_loss_weights = (
            list(head_loss_weights)
            if head_loss_weights is not None
            else [1.0] * len(self.num_classes)
        )
        self.eval_head = eval_head

    def extract_feat(self, input_dict):
        point = Point(input_dict)
        point = self.backbone(point)
        while "pooling_parent" in point.keys():
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        return point.feat

    def forward(self, input_dict, head=None):
        feat = self.extract_feat(input_dict)
        if self.training:
            head_id = input_dict["head"].long().view(-1)
            segment = input_dict["segment"]
            loss = feat.new_zeros(())
            for h, seg_head in enumerate(self.seg_heads):
                mask = head_id == h
                if mask.any() and (segment[mask] != -1).any():
                    logits = seg_head(feat[mask])
                    loss = loss + self.head_loss_weights[h] * self.criteria(
                        logits, segment[mask]
                    )
                else:
                    # keep every head in the graph for DDP
                    loss = loss + 0.0 * sum(p.sum() for p in seg_head.parameters())
            return dict(loss=loss)
        if head is None:
            head = self.eval_head
        if head is None:
            head = int(input_dict["head"].view(-1)[0]) if "head" in input_dict else 0
        seg_logits = self.seg_heads[head](feat)
        return_dict = dict(seg_logits=seg_logits)
        if "segment" in input_dict.keys():
            return_dict["loss"] = self.criteria(seg_logits, input_dict["segment"])
        return return_dict
