# E2: G2+G3 + stronger geometric aug on rt9 samples (dropout, full z-rot, tilt, scale 0.8-1.2, jitter)
_base_ = ["./P-G23.py"]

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
            dict(type="WaymoDataset", split="train_q", data_root="data/waymo",
                 transform={{_base_.waymo_train_transform}}, test_mode=False, ignore_index=-1),
            dict(type="WaymoDataset", split="abl_train", data_root="data/rt9",
                 transform=_rt9_strong, test_mode=False, ignore_index=-1, loop=1),
        ],
    ),
)
