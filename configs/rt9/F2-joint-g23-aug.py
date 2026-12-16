# F2: F1 + strong geometric augmentation on rt9 samples (E2). Inconclusive in the 25-min proxy;
# augmentation usually needs a long schedule, so it is tested at full scale.
_base_ = ["./F1-joint-g23.py"]

_rt9_strong = [
    dict(type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.5),
    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=1.0),
    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
    dict(type="RandomScale", scale=[0.8, 1.2]),
    dict(type="RandomFlip", p=0.5),
    dict(type="RandomJitter", sigma=0.01, clip=0.05),
    dict(type="GridSample", grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True),
    dict(type="AddHeadId", head=1),
    dict(type="ToTensor"),
    dict(type="Update", keys_dict={"grid_size": 0.05}),
    dict(type="Collect", keys=("coord", "grid_coord", "segment", "head", "grid_size"),
         feat_keys=("coord", "strength")),
]
data = dict(
    train=dict(
        type="ConcatDataset",
        datasets=[
            dict(type="WaymoDataset", split="training", data_root="data/waymo",
                 transform={{_base_.waymo_train_transform}}, test_mode=False, ignore_index=-1),
            dict(type="WaymoDataset", split="train", data_root="data/rt9",
                 transform=_rt9_strong, test_mode=False, ignore_index=-1, loop={{_base_.rt9_loop}}),
        ],
    ),
)
