# K4: 4-class joint training with the gate + dataset prompt structure (G2+G3, HierSegmentor).
# rt9 4-class logit = gate * log(sum of Waymo fine probs in the group) + (1 - gate) * coarse logit;
# noise has no Waymo group, so it comes from the coarse head only. Waymo head = 22-class seg_head.
# Warm start from F1-best (G2+G3, 9 classes): backbone, Waymo head and prompts load; coarse head
# and gate are re-initialized. Everything else = K1.
_base_ = ["./K1-base.py"]

model = dict(
    type="HierSegmentor",
    mode="gate",
    domain_prompt=True,
    groups=[
        [0, 1, 2, 3, 4, 5, 6, 11, 12],  # dynamic: vehicles, VRUs, Bicycle, Motorcycle
        [7, 8, 9, 10, 13, 14, 15, 16, 19, 20, 21],  # static (incl. non-drivable ground)
        [17, 18],  # drivable: Road, Lane Marker
        [],  # noise: rt9 only
    ],
)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", metric_exclude=[]),
    dict(type="CheckpointSaver", save_freq=None),
]
