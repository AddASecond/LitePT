# E3: G2+G3 with rt9 repeated twice per epoch (rt9 share 37% -> 53%); same iteration budget via 4 epochs.
_base_ = ["./P-G23.py"]

epoch = 4
eval_epoch = 4
data = dict(
    train=dict(
        type="ConcatDataset",
        datasets=[
            dict(type="WaymoDataset", split="train_q", data_root="data/waymo",
                 transform={{_base_.waymo_train_transform}}, test_mode=False, ignore_index=-1),
            dict(type="WaymoDataset", split="abl_train", data_root="data/rt9",
                 transform={{_base_.rt9_train_transform}}, test_mode=False, ignore_index=-1, loop=2),
        ],
    ),
)
