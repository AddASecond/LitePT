# F3: full-scale joint training with G4 (GatedJointSegmentor: bidirectional probability-space gates,
# shared coarse head trained by both datasets, dataset prompt). Data/schedule = J1 and F1.
_base_ = ["./F1-joint-g23.py"]

model = dict(type="GatedJointSegmentor", domain_prompt=True, shared_aux_weight=1.0)
