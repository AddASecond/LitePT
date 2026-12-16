# E4: E1 + E2 + E3 combined: rt9 class-weighted CE, strong rt9 aug, rt9 loop 2 (4 epochs)
_base_ = ["./P-G23.py"]

epoch = 4
eval_epoch = 4
model = dict(rt9_ce_weight=[0.32, 1.55, 2.0, 1.42, 0.31, 0.31, 1.94, 0.51, 0.64])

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
                 transform=_rt9_strong, test_mode=False, ignore_index=-1, loop=2),
        ],
    ),
)
