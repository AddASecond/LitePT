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
        head_criteria=None,
    ):
        super().__init__()
        self.num_classes = list(num_classes)
        # optional per-head criteria (e.g. class weights for one dataset only)
        self.head_criteria = (
            [build_criteria(c) if c is not None else None for c in head_criteria]
            if head_criteria is not None
            else None
        )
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
            out = dict()
            for h, seg_head in enumerate(self.seg_heads):
                mask = head_id == h
                if mask.any() and (segment[mask] != -1).any():
                    logits = seg_head(feat[mask])
                    crit = self.criteria
                    if self.head_criteria is not None and self.head_criteria[h] is not None:
                        crit = self.head_criteria[h]
                    l = crit(logits, segment[mask])
                    out[f"loss_h{h}"] = l.detach()
                    loss = loss + self.head_loss_weights[h] * l
                else:
                    # keep every head in the graph for DDP
                    loss = loss + 0.0 * sum(p.sum() for p in seg_head.parameters())
            out["loss"] = loss
            return out
        if head is None:
            head = self.eval_head
        if head is None:
            head = int(input_dict["head"].view(-1)[0]) if "head" in input_dict else 0
        seg_logits = self.seg_heads[head](feat)
        return_dict = dict(seg_logits=seg_logits)
        if "segment" in input_dict.keys():
            return_dict["loss"] = self.criteria(seg_logits, input_dict["segment"])
        return return_dict


# Waymo (22) -> rt9 (9) hierarchy; rt9 classes 7 (Fence) and 8 (Noise) have no Waymo parent.
WAYMO_TO_RT9_GROUPS = [
    [17, 18],  # Drivable <- Road, Lane Marker
    [19, 20, 21],  # undrivable <- Other Ground, Walkable, Sidewalk
    [0, 1, 2, 3, 4, 5, 6, 11, 12],  # Movable
    [16],  # Curb
    [14, 15],  # Vegetation <- Vegetation, Tree Trunk
    [13],  # Building
    [7, 8, 9, 10],  # Unmovable <- Sign, Traffic Light, Pole, Construction Cone
    [],  # Fence
    [],  # Noise
]


@MODELS.register_module()
class HierSegmentor(MultiHeadSegmentor):
    """Joint Waymo (head 0, 22 cls) + rt9 (head 1, 9 cls) with the class hierarchy.

    mode="unified" (G1): one fine head = Waymo 22 (``seg_head``) + 2 extra (Fence, Noise).
        Waymo points: criteria on the 22 logits. rt9 points: coarse log-prob =
        logsumexp of the member fine logits - logsumexp of all 24 (partial labels).
    mode="gate" (G2): fine head (``seg_head``, 22) + coarse head (``coarse_head``, 9) +
        per-point per-class gate g = sigmoid(gate(feat)). rt9 logit
        z_c = g_c * log(sum_{f in c} softmax22_f) + (1 - g_c) * coarse_c; g = 0 for Fence/Noise.
    domain_prompt (G3): per-dataset affine on input features and a per-dataset additive
        embedding after the stem (PPT-like dataset conditioning, cheap version).
    Criteria are fed log-probabilities where needed: CE(log_softmax) and Lovasz(softmax)
    are invariant to already-normalized log-probs.
    """

    def __init__(self, backbone_out_channels, backbone=None, criteria=None, mode="gate",
                 domain_prompt=False, head_loss_weights=(1.0, 1.0), eval_head=1,
                 num_domains=2, stem_channels=36, in_channels=4, num_classes=None,
                 rt9_ce_weight=None, groups=None, head_criteria=None):
        nn.Module.__init__(self)
        # groups[c] = Waymo ids that make up rt9 class c; rt9-only classes (empty) come last
        groups = [list(g) for g in (groups if groups is not None else WAYMO_TO_RT9_GROUPS)]
        self.K = len(groups)
        self.NG = sum(1 for g in groups if g)
        assert all(groups[:self.NG]) and not any(groups[self.NG:]), "empty groups must be last"
        self.num_classes = [22, self.K]
        self.mode = mode
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)
        self.criteria_rt9 = self.criteria
        if rt9_ce_weight is not None:
            import copy
            crit = copy.deepcopy(list(criteria))
            for c in crit:
                if c["type"] == "CrossEntropyLoss":
                    c["weight"] = list(rt9_ce_weight)
            self.criteria_rt9 = build_criteria(crit)
        self.head_loss_weights = list(head_loss_weights)
        self.eval_head = eval_head
        C = backbone_out_channels
        self.seg_head = nn.Linear(C, 22)  # name matches the released ckpt
        if mode == "unified":
            self.extra_head = nn.Linear(C, self.K - self.NG)
        elif mode == "gate":
            self.coarse_head = nn.Linear(C, self.K)
            self.gate = nn.Linear(C, self.K)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        else:
            raise ValueError(mode)
        M = torch.zeros(self.K, 22, dtype=torch.bool)
        for c, fs in enumerate(groups):
            M[c, fs] = True
        self.register_buffer("group_mask", M, persistent=False)
        self.domain_prompt = domain_prompt
        if domain_prompt:
            self.in_scale = nn.Parameter(torch.zeros(num_domains, in_channels))
            self.in_shift = nn.Parameter(torch.zeros(num_domains, in_channels))
            self.stem_prompt = nn.Parameter(torch.zeros(num_domains, stem_channels))

    def extract_feat(self, input_dict, head_id=None):
        if not self.domain_prompt:
            return super().extract_feat(input_dict)
        bb = self.backbone
        d = head_id
        f = input_dict["feat"]
        # torch.where instead of param[d]: index backward with 2 unique ids over ~1M
        # points serializes on atomics and is ~3x slower overall
        is1 = (d == 1).unsqueeze(1)
        pick = lambda P: torch.where(is1, P[1], P[0]).to(f.dtype)
        input_dict["feat"] = f * (1 + pick(self.in_scale)) + pick(self.in_shift)
        point = Point(input_dict)
        if bb.enc_attn[0]:
            point.serialization(order=bb.order, shuffle_orders=bb.shuffle_orders)
        point.sparsify()
        point = bb.embedding(point)
        point.feat = point.feat + torch.where(is1, self.stem_prompt[1], self.stem_prompt[0]).to(point.feat.dtype)
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        point = bb.enc(point)
        if not bb.enc_mode:
            point = bb.dec(point)
        while "pooling_parent" in point.keys():
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        return point.feat

    def _logp_coarse_from_fine(self, fine_logits, extra=None):
        # log sum_{f in c} p_f, with p over 22 (gate) or 24 (unified) classes
        allz = fine_logits if extra is None else torch.cat([fine_logits, extra], 1)
        lse_all = torch.logsumexp(allz, dim=1, keepdim=True)
        neg = torch.finfo(fine_logits.dtype).min
        out = []
        for c in range(self.K):
            if c < self.NG:
                z = fine_logits.masked_fill(~self.group_mask[c], neg)
                out.append(torch.logsumexp(z, dim=1, keepdim=True))
            elif extra is not None:
                out.append(extra[:, c - self.NG : c - self.NG + 1])
            else:
                out.append(None)
        return out, lse_all

    def rt9_logits(self, feat):
        fine = self.seg_head(feat).float()
        if self.mode == "unified":
            extra = self.extra_head(feat).float()
            parts, lse = self._logp_coarse_from_fine(fine, extra)
            return torch.cat(parts, 1) - lse
        parts, lse = self._logp_coarse_from_fine(fine)
        coarse = self.coarse_head(feat).float()
        g = torch.sigmoid(self.gate(feat).float())
        g = torch.cat([g[:, :self.NG], torch.zeros_like(g[:, self.NG:])], 1)
        logp = torch.cat([p - lse for p in parts[:self.NG]] + [coarse[:, self.NG:]], 1)
        return g * logp + (1 - g) * coarse

    def head_logits(self, feat, head):
        return self.seg_head(feat) if head == 0 else self.rt9_logits(feat)

    def forward(self, input_dict, head=None):
        head_pt = input_dict["head"].long().view(-1) if "head" in input_dict else None
        if self.training:
            feat = self.extract_feat(input_dict, head_pt)
            segment = input_dict["segment"]
            out = dict()
            loss = feat.new_zeros(())
            for h in (0, 1):
                mask = head_pt == h
                if mask.any() and (segment[mask] != -1).any():
                    crit = self.criteria if h == 0 else self.criteria_rt9
                    l = crit(self.head_logits(feat[mask], h), segment[mask])
                    out[f"loss_h{h}"] = l.detach()
                    loss = loss + self.head_loss_weights[h] * l
            loss = loss + 0.0 * sum(p.sum() for p in self.parameters() if p.requires_grad)
            out["loss"] = loss
            return out
        if head is None:
            head = self.eval_head
        if head is None:
            head = int(head_pt[0]) if head_pt is not None else 0
        if head_pt is None:
            head_pt = torch.full((input_dict["feat"].shape[0],), head, dtype=torch.long,
                                 device=input_dict["feat"].device)
        feat = self.extract_feat(input_dict, head_pt)
        seg_logits = self.head_logits(feat, head)
        ret = dict(seg_logits=seg_logits)
        if "segment" in input_dict.keys():
            ret["loss"] = self.criteria(seg_logits, input_dict["segment"])
        return ret


@MODELS.register_module()
class GatedJointSegmentor(HierSegmentor):
    """G4: bidirectional probability-space gates around a coarse head shared by both datasets.

    shared  : Linear -> 9 rt9-level classes, trained by BOTH datasets (Waymo GT mapped 22->7 groups).
    Waymo   : P_w(f) = g_w * P_shared(c(f) | c<7) * softmax_within_group(seg_head)_f + (1-g_w) * softmax(seg_head)_f
    rt9     : P_r(c) = g_r * P_shared(c) + (1-g_r) * softmax(rt9_head)_c
    g_w, g_r: per-point scalar gates (sigmoid), mixing calibrated distributions, so neither expert can win
              by rescaling logits. Aux CE on the shared head from both datasets keeps it trained even if a
              gate leans to the direct head. Criteria get log-probabilities (CE/Lovasz invariant to that).
    """

    def __init__(self, backbone_out_channels, backbone=None, criteria=None, domain_prompt=True,
                 shared_aux_weight=1.0, **kw):
        kw.pop("mode", None)
        super().__init__(backbone_out_channels, backbone=backbone, criteria=criteria, mode="gate",
                         domain_prompt=domain_prompt, **kw)
        C = backbone_out_channels
        del self.coarse_head, self.gate
        self.shared_head = nn.Linear(C, 9)
        self.rt9_head = nn.Linear(C, 9)
        self.gate_w = nn.Linear(C, 1)
        self.gate_r = nn.Linear(C, 1)
        for g in (self.gate_w, self.gate_r):
            nn.init.zeros_(g.weight); nn.init.zeros_(g.bias)
        # Waymo starts on the released (already good) fine head, g_w = sigmoid(-2) = 0.12;
        # the shared head is trained by the aux loss and the gate opens as it becomes useful
        nn.init.constant_(self.gate_w.bias, -2.0)
        self.shared_aux_weight = shared_aux_weight
        f2c = torch.zeros(22, dtype=torch.long)
        for c, fs in enumerate(WAYMO_TO_RT9_GROUPS):
            for f in fs:
                f2c[f] = c
        self.register_buffer("f2c", f2c, persistent=False)

    def _waymo_logp(self, feat):
        fine = self.seg_head(feat).float()
        shared = self.shared_head(feat).float()[:, :7]
        logp_c = torch.log_softmax(shared, 1)  # renormalized over the 7 Waymo-mappable groups
        neg = torch.finfo(fine.dtype).min
        # log softmax within each group, gathered back to the 22 fine classes
        within = torch.zeros_like(fine)
        for c, fs in enumerate(WAYMO_TO_RT9_GROUPS[:7]):
            z = fine.masked_fill(~self.group_mask[c], neg)
            within = torch.where(self.group_mask[c], z - torch.logsumexp(z, 1, keepdim=True), within)
        logp_hier = logp_c[:, self.f2c] + within
        logp_direct = torch.log_softmax(fine, 1)
        g = torch.sigmoid(self.gate_w(feat).float())
        return torch.logaddexp(torch.log(g) + logp_hier, torch.log1p(-g) + logp_direct)

    def _rt9_logp(self, feat):
        g = torch.sigmoid(self.gate_r(feat).float())
        a = torch.log(g) + torch.log_softmax(self.shared_head(feat).float(), 1)
        b = torch.log1p(-g) + torch.log_softmax(self.rt9_head(feat).float(), 1)
        return torch.logaddexp(a, b)

    def head_logits(self, feat, head):
        return self._waymo_logp(feat) if head == 0 else self._rt9_logp(feat)

    def forward(self, input_dict, head=None):
        if not self.training:
            return super().forward(input_dict, head)
        head_pt = input_dict["head"].long().view(-1)
        feat = self.extract_feat(input_dict, head_pt)
        segment = input_dict["segment"]
        out, loss = dict(), feat.new_zeros(())
        shared_logits, shared_tgt = [], []
        for h in (0, 1):
            mask = head_pt == h
            if mask.any() and (segment[mask] != -1).any():
                f, s = feat[mask], segment[mask]
                crit = self.criteria if h == 0 else self.criteria_rt9
                l = crit(self.head_logits(f, h), s)
                out[f"loss_h{h}"] = l.detach()
                loss = loss + self.head_loss_weights[h] * l
                shared_logits.append(self.shared_head(f).float())
                shared_tgt.append(torch.where(s >= 0, self.f2c[s.clamp(min=0)], s) if h == 0 else s)
        if shared_logits and self.shared_aux_weight > 0:
            la = nn.functional.cross_entropy(torch.cat(shared_logits), torch.cat(shared_tgt), ignore_index=-1)
            out["loss_shared"] = la.detach()
            loss = loss + self.shared_aux_weight * la
        loss = loss + 0.0 * sum(p.sum() for p in self.parameters() if p.requires_grad)
        out["loss"] = loss
        return out
