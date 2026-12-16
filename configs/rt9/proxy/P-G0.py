# Proxy (about 25 min on one B200) for comparing joint architectures.
# Waymo: 100 of 798 training segments (3,029 frames); rt9: abl_train (32 clips, 1,728 frames).
# Selection/eval: rt9 ablation val clips (4 held-out train clips), 9-class mIoU.
# G0 = current J1 structure (two independent linear heads).
_base_ = ["../joint-litept-small-v1m1.py"]

epoch = 5
eval_epoch = 5
seed = 0

data = dict(
    train=dict(
        type="ConcatDataset",
        datasets=[
            dict(type="WaymoDataset", split="train_q", data_root="data/waymo",
                 transform={{_base_.waymo_train_transform}}, test_mode=False, ignore_index=-1),
            dict(type="WaymoDataset", split="abl_train", data_root="data/rt9",
                 transform={{_base_.rt9_train_transform}}, test_mode=False, ignore_index=-1, loop=1),
        ],
    ),
    val=dict(split=["abl_vc_train", "abl_vc_vf"]),
    test=dict(split=["abl_vc_train", "abl_vc_vf"]),
)
