# Ablation base (A0): H1 recipe, trained on 32 train clips, selected on 4 held-out train clips
# (data/rt9/split_ablation.json). test_clip is not touched by ablations.
_base_ = ["../semseg-litept-small-v1m1-ft.py"]

data = dict(
    train=dict(split="abl_train"),
    val=dict(split=["abl_vc_train", "abl_vc_vf"]),
    test=dict(split=["abl_vc_train", "abl_vc_vf"]),
)
