import torch

from utils.registry import Registry

MODELS = Registry("models")
MODULES = Registry("modules")


def _use_native_spconv_on_new_gpus(model):
    """Prebuilt spconv (cu12x wheels) cannot run its implicit-GEMM kernels on
    sm_100+ (B200): algorithm tuning fails in fp16/bf16 and NVRTC rejects the
    arch in fp32. ConvAlgo.Native works there, in fp16 as well."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        return model
    try:
        from spconv.core import ConvAlgo
        from spconv.pytorch.conv import SparseConvolution
    except ImportError:
        return model
    for m in model.modules():
        if isinstance(m, SparseConvolution):
            m.algo = ConvAlgo.Native
    return model


def build_model(cfg):
    """Build models."""
    return _use_native_spconv_on_new_gpus(MODELS.build(cfg))
