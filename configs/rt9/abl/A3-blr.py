# A3: A0 with backbone (block) lr x3: 0.0002 -> 0.0006
_base_ = ["./A0-base.py"]

scheduler = dict(max_lr=[0.002, 0.0006])
param_dicts = [dict(keyword="block", lr=0.0006)]
