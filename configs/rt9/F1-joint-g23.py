# F1: full-scale joint training with the structure picked by the proxy runs (G2+G3):
# soft-gate hierarchical rt9 head + dataset prompt (HierSegmentor). Everything else = J1
# (full Waymo train + all 36 rt9 train clips x4, 15 epochs), so F1 vs J1 isolates the structure.
_base_ = ["./joint-litept-small-v1m1.py"]

model = dict(type="HierSegmentor", mode="gate", domain_prompt=True)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", metric_exclude=[]),
    dict(type="CheckpointSaver", save_freq=5),
]
