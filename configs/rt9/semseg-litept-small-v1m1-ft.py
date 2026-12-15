# H1 baseline: the released LitePT-S Waymo recipe, fine-tuned on rt9-v1 (9 classes).
# Initialize with the HF Waymo checkpoint (-w); the 22-class seg head is skipped
# by shape and trained from scratch. Model selection: val_frame mIoU without Noise.
_base_ = ["../_base_/default_runtime.py"]

batch_size = 12  # total over all GPUs
num_worker = 24
mix_prob = 0.8
empty_cache = False
enable_amp = True
enable_wandb = False
seed = 0

model = dict(
    type="DefaultSegmentorV2",
    num_classes=9,
    backbone_out_channels=72,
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

epoch = 50
eval_epoch = 50
optimizer = dict(type="AdamW", lr=0.002, weight_decay=0.005)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.002, 0.0002],
    pct_start=0.04,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=100.0,
)
param_dicts = [dict(keyword="block", lr=0.0002)]

dataset_type = "WaymoDataset"
data_root = "data/rt9"
ignore_index = -1
names = ["Drivable", "undrivable", "Movable", "Curb", "Vegetation", "Building", "Unmovable", "Fence", "Noise"]

train_transform = [
    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
    dict(type="RandomScale", scale=[0.9, 1.1]),
    dict(type="RandomFlip", p=0.5),
    dict(type="RandomJitter", sigma=0.005, clip=0.02),
    dict(type="GridSample", grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True),
    dict(type="ToTensor"),
    dict(type="Update", keys_dict={"grid_size": 0.05}),
    dict(type="Collect", keys=("coord", "grid_coord", "segment", "grid_size"), feat_keys=("coord", "strength")),
]
val_transform = [
    dict(type="Copy", keys_dict={"segment": "origin_segment"}),
    dict(type="GridSample", grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True, return_inverse=True),
    dict(type="ToTensor"),
    dict(type="Collect", keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"), feat_keys=("coord", "strength")),
]

data = dict(
    num_classes=9,
    ignore_index=ignore_index,
    names=names,
    train=dict(type=dataset_type, split="train", data_root=data_root, transform=train_transform,
               test_mode=False, ignore_index=ignore_index),
    val=dict(type=dataset_type, split="val_frame", data_root=data_root, transform=val_transform,
             test_mode=False, ignore_index=ignore_index),
    test=dict(type=dataset_type, split="val_frame", data_root=data_root, transform=val_transform,
              test_mode=False, ignore_index=ignore_index),
)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", metric_exclude=[8]),
    dict(type="CheckpointSaver", save_freq=None),
]
