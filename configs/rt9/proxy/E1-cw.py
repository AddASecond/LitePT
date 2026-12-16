# E1: G2+G3 + class-weighted CE on the rt9 head only (w ~ freq^-0.5, mean 1). Waymo CE unweighted.
_base_ = ["./P-G23.py"]

model = dict(rt9_ce_weight=[0.32, 1.55, 2.0, 1.42, 0.31, 0.31, 1.94, 0.51, 0.64])
