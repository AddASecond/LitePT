# A2: A0 + stronger geometric aug for cross-clip generalization
_base_ = ["./A0-base.py"]

data = dict(
    train=dict(transform=[
        dict(type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.5),
        dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=1.0),
        dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
        dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
        dict(type="RandomScale", scale=[0.8, 1.2]),
        dict(type="RandomFlip", p=0.5),
        dict(type="RandomJitter", sigma=0.01, clip=0.05),
        dict(type="GridSample", grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True),
        dict(type="ToTensor"),
        dict(type="Update", keys_dict={"grid_size": 0.05}),
        dict(type="Collect", keys=("coord", "grid_coord", "segment", "grid_size"), feat_keys=("coord", "strength")),
    ]),
)
