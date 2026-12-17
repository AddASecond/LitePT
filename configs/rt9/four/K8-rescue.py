# K8: continue K1 on rt9_rescue: Noise within 10 cm of the single-frame fitted ground and with no other-class ground point within 0.5 m relabeled Drivable (tools/rescue_drivable.py); selected on rt9_rescue val_frame.
# K*: joint Waymo (22 cls, head 0) + rt9-v1 in the 4-class space (dynamic, static, drivable, noise; head 1).
# Warm start from J1-best (-w); the rt9 head is re-initialized. rt9 removed_dynamic (-1) = dynamic.
# Shared LitePT-S backbone, initialized with the HF Waymo checkpoint (-w);
# its seg_head is loaded into seg_heads.0. Selection: rt9 val_frame mIoU w/o Noise.
_base_ = ["../../_base_/default_runtime.py"]

batch_size = 12
num_worker = 24
mix_prob = 0.8
empty_cache = False
enable_amp = True
enable_wandb = False
seed = 0
rt9_loop = 4

model = dict(
    type="MultiHeadSegmentor",
    num_classes=(22, 4),
    head_criteria=None,
    backbone_out_channels=72,
    head_loss_weights=(1.0, 1.0),
    eval_head=1,
    backbone=dict(
        type="LitePT",
        in_channels=4,
        order=["z", "z-trans", "hilbert", "hilbert-trans"],
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_conv=(True, True, True, False, False),
        enc_attn=(False, False, False, True, True),
        enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
        dec_depths=(0, 0, 0, 0),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
        dec_patch_size=(1024, 1024, 1024, 1024),
        dec_conv=(False, False, False, False),
        dec_attn=(False, False, False, False),
        dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enc_mode=False,
    ),
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
)

epoch = 5
eval_epoch = 5
optimizer = dict(type="AdamW", lr=0.0005, weight_decay=0.005)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.0005, 0.0005 / 10],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=100.0,
)
param_dicts = [dict(keyword="block", lr=0.0005 / 10)]

ignore_index = -1
waymo_names = [
    "Car", "Truck", "Bus", "Other Vehicle", "Motorcyclist", "Bicyclist", "Pedestrian", "Sign",
    "Traffic Light", "Pole", "Construction Cone", "Bicycle", "Motorcycle", "Building", "Vegetation",
    "Tree Trunk", "Curb", "Road", "Lane Marker", "Other Ground", "Walkable", "Sidewalk",
]
rt9_names = ["dynamic", "static", "drivable", "noise"]
_four = dict(type="RemapSegment", lut=[2, 1, 0, 1, 1, 1, 1, 1, 3], neg_value=0)


_train_aug = [
    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
    dict(type="RandomScale", scale=[0.9, 1.1]),
    dict(type="RandomFlip", p=0.5),
    dict(type="RandomJitter", sigma=0.005, clip=0.02),
    dict(type="GridSample", grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True),
]
_train_post = [
    dict(type="ToTensor"),
    dict(type="Update", keys_dict={"grid_size": 0.05}),
    dict(type="Collect", keys=("coord", "grid_coord", "segment", "head", "grid_size"),
         feat_keys=("coord", "strength")),
]
waymo_train_transform = _train_aug + [dict(type="AddHeadId", head=0)] + _train_post
rt9_train_transform = [_four] + _train_aug + [dict(type="AddHeadId", head=1)] + _train_post


val_transform = [
    _four,
    dict(type="Copy", keys_dict={"segment": "origin_segment"}),
    dict(type="GridSample", grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True, return_inverse=True),
    dict(type="AddHeadId", head=1),
    dict(type="ToTensor"),
    dict(type="Collect", keys=("coord", "grid_coord", "segment", "origin_segment", "inverse", "head"),
         feat_keys=("coord", "strength")),
]

data = dict(
    # the in-training evaluator scores the rt9 head on rt9 val_frame
    num_classes=4,
    ignore_index=ignore_index,
    names=rt9_names,
    train=dict(
        type="ConcatDataset",
        datasets=[
            dict(type="WaymoDataset", split="training", data_root="data/waymo",
                 transform=waymo_train_transform, test_mode=False, ignore_index=ignore_index),
            dict(type="WaymoDataset", split="train", data_root="data/rt9_rescue",
                 transform=rt9_train_transform, test_mode=False, ignore_index=ignore_index, loop=rt9_loop),
        ],
    ),
    val=dict(type="WaymoDataset", split="val_frame", data_root="data/rt9_rescue", transform=val_transform,
             test_mode=False, ignore_index=ignore_index),
    test=dict(type="WaymoDataset", split="val_frame", data_root="data/rt9_rescue", transform=val_transform,
              test_mode=False, ignore_index=ignore_index),
)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", metric_exclude=[]),
    dict(type="CheckpointSaver", save_freq=None),
]
