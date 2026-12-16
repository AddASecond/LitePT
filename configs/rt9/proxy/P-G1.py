# Proxy G1: HierSegmentor mode=unified, domain_prompt=False (see models/default.py).
_base_ = ["./P-G0.py"]

model = dict(type="HierSegmentor", mode="unified", domain_prompt=False)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", metric_exclude=[]),
    dict(type="CheckpointSaver", save_freq=None),
]
