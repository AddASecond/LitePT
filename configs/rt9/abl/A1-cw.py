# A1: A0 + class-weighted CE, w ~ freq^-0.5 normalized to mean 1
# order: Drivable, undrivable, Movable, Curb, Vegetation, Building, Unmovable, Fence, Noise
_base_ = ["./A0-base.py"]

model = dict(
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1,
             weight=[0.32, 1.55, 2.0, 1.42, 0.31, 0.31, 1.94, 0.51, 0.64]),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
)
