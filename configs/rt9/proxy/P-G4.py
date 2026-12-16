# Proxy G4: GatedJointSegmentor (bidirectional probability-space gates + shared coarse head
# trained by both datasets) with the dataset prompt. Same proxy data/schedule as P-G0..P-G23.
_base_ = ["./P-G23.py"]

model = dict(type="GatedJointSegmentor", domain_prompt=True, shared_aux_weight=1.0)
