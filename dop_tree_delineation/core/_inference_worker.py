"""Standalone worker process for TorchScript inference.

Invoked via ``subprocess`` from :mod:`core.inference` so that every bit of
PyTorch code — ``torch.jit.load`` and the model forward passes — runs OUTSIDE
QGIS's embedded CPython process.

Why: QGIS's embedded interpreter has a reproducible (if non-deterministic)
heap-corruption abort (``munmap_chunk(): invalid pointer``) somewhere in
torch's JIT internals (``SourceImporterImpl::attributeAssignmentSpecialHandlingHack``'s
static ``std::regex`` compiler). A plain, real ``python3`` process running the
exact same torch build against the exact same models never crashes — only the
QGIS-embedded process does, most likely due to a libstdc++/allocator ABI
mismatch between the official PyTorch manylinux wheel and whatever QGIS/Qt/GDAL
link against. See repo memory ``tcd-torch-jit-qgis-crash.md`` for the full
investigation (including the two prior mitigation attempts — torch version
pinning and disabling the JIT profiling executor — that did NOT fix it).

This script deliberately has no ``qgis`` imports so it can run standalone.

Usage:
    python3 _inference_worker.py <input_npy> <config_json> <output_npy>

``config_json`` keys:
    model_paths: list[str]   -- TorchScript ``.pt`` model files.
    tile_size: int
    overlap: int
    device: "cpu" | "cuda"
    extra_sys_path: list[str] -- directories prepended to ``sys.path`` before
        importing torch / the plugin package (so this subprocess can reach
        the same torch install and reuse the plugin's tiling helpers).

Progress is reported to stdout as lines ``PROGRESS <done> <total>``; any other
stdout/stderr line is diagnostic output the parent process may surface.
"""

from __future__ import annotations

import json
import sys


def main() -> int:
    if len(sys.argv) != 4:
        print(
            "usage: _inference_worker.py <input_npy> <config_json> <output_npy>",
            file=sys.stderr,
        )
        return 2

    input_npy, config_json, output_npy = sys.argv[1:4]

    with open(config_json, "r", encoding="utf-8") as fh:
        config = json.load(fh)

    for path in reversed(config.get("extra_sys_path", [])):
        if path and path not in sys.path:
            sys.path.insert(0, path)

    import numpy as np
    import torch

    from dop_tree_delineation.core.inference import (
        _NETWORK_STRIDE,
        _pad_to_multiple,
        _tiles,
    )
    from dop_tree_delineation.core.model_utils import load_models

    device = torch.device(config["device"])
    models = load_models(config["model_paths"], device)

    stack = np.load(input_npy)
    _, height, width = stack.shape
    accum = np.zeros((3, height, width), dtype="float32")
    counts = np.zeros((height, width), dtype="float32")

    windows = list(_tiles(height, width, config["tile_size"], config["overlap"]))
    total = max(len(windows), 1)

    with torch.no_grad():
        for i, (r0, c0, r1, c1) in enumerate(windows):
            tile = stack[:, r0:r1, c0:c1]
            tile_padded, tile_h, tile_w = _pad_to_multiple(tile, _NETWORK_STRIDE)
            inp = torch.from_numpy(tile_padded[None, ...]).to(device)

            out = None
            for model in models:
                pred = model(inp)
                if isinstance(pred, (list, tuple)):
                    pred = pred[0]
                pred = torch.sigmoid(pred)
                out = pred if out is None else out + pred
            out = (out / len(models)).squeeze(0).cpu().numpy()
            out = out[:, :tile_h, :tile_w]

            accum[:, r0:r1, c0:c1] += out[:3]
            counts[r0:r1, c0:c1] += 1.0

            print(f"PROGRESS {i + 1} {total}", flush=True)

    counts[counts == 0] = 1.0
    result = accum / counts[None, ...]
    np.save(output_npy, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
