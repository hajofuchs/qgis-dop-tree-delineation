"""Model loading helpers for TorchScript TreeCrownDelineation models.

Kept separate so both the Processing algorithm and the GUI QgsTask can reuse it.
All torch imports are local to the functions so importing this module never fails
when PyTorch is absent.
"""

from __future__ import annotations

import os


def resolve_device(device: str):
    """Resolve a device string ("auto"/"cpu"/"cuda") to a torch.device.

    Falls back to CPU when CUDA is requested but unavailable.
    """
    import torch

    if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
        if torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def load_models(model_paths, device):
    """Load one or more TorchScript models and put them in eval mode.

    :param model_paths: iterable of file paths to ``.pt`` TorchScript models.
    :param device: a torch.device to map the models onto.
    :returns: list of loaded models.
    :raises FileNotFoundError: if a model file does not exist.

    .. note::
       This function imports torch, so it must only ever be called from the
       isolated inference subprocess (see :mod:`core._inference_worker`),
       never from within QGIS's own embedded process — see repo memory
       ``tcd-torch-jit-qgis-crash.md``.
    """
    import torch

    models = []
    for path in model_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        model = torch.jit.load(path, map_location=device)
        model.eval()
        models.append(model)
    return models
