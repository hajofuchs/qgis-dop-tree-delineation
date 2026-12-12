"""Tiled U-Net inference + polygon extraction for tree crown delineation.

This module is intentionally GUI-agnostic: the Processing algorithm calls
:func:`run_delineation` directly.

Heavy scientific dependencies (torch, numpy, scipy/scikit-image, GDAL) are
imported lazily inside functions so that merely importing this module — e.g. when
QGIS scans the plugin — never fails on a machine without PyTorch installed.

The polygon extraction implemented here is a self-contained watershed based on the
three model outputs (tree-cover mask, crown outlines, distance transform). For the
exact behaviour of the paper you can instead delegate to the upstream
``treecrowndelineation`` package's extraction utilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class InferenceConfig:
    """All parameters needed to run one delineation job."""

    raster_path: str
    model_paths: List[str]
    red_band: int = 1  # 1-based band index (as reported by QGIS)
    nir_band: int = 4  # 1-based; used only when use_ndvi is True
    use_ndvi: bool = True
    rescale_ndvi: bool = True
    divide_by: float = 255.0
    min_dist: int = 7
    sigma: float = 2.0
    label_threshold: float = 0.5
    binary_threshold: float = 0.1
    tile_size: int = 1024
    overlap: int = 64
    device: str = "auto"
    # R, G, B, NIR of a 4-band aerial orthophoto, as the pretrained models expect
    input_bands: List[int] = field(default_factory=lambda: [1, 2, 3, 4])


def output_fields():
    """Return the QgsFields schema for the output crown polygons."""
    from qgis.core import QgsField, QgsFields
    from qgis.PyQt.QtCore import QVariant

    fields = QgsFields()
    fields.append(QgsField("crown_id", QVariant.Int))
    fields.append(QgsField("area", QVariant.Double))
    return fields


def required_band_count(config) -> int:
    """Highest 1-based band index the configuration reads from the raster."""
    bands = list(config.input_bands)
    if config.use_ndvi:
        bands += [config.red_band, config.nir_band]
    return max(bands)


def check_band_count(config, band_count: int) -> None:
    """Raise a ValueError with a clear message if the raster has too few bands."""
    needed = required_band_count(config)
    if band_count >= needed:
        return
    message = (
        f"The input raster has {band_count} band(s), but band {needed} is required "
        f"(bands used: {', '.join(map(str, config.input_bands))}"
        + (f"; NDVI from red band {config.red_band} and NIR band {config.nir_band}" if config.use_ndvi else "")
        + ")."
    )
    if band_count == 3:
        message += (
            " RGB images without a NIR band are not supported: the pretrained models "
            "(tcd-20cm-RGBI) expect 4 bands R, G, B, NIR plus the NDVI computed from them."
        )
    raise ValueError(message)


def _read_stack(config, feedback):
    """Read the input bands (and optional NDVI) into a float32 (C, H, W) array."""
    import numpy as np
    from osgeo import gdal

    gdal.UseExceptions()
    ds = gdal.Open(config.raster_path)
    if ds is None:
        raise RuntimeError(f"Could not open raster: {config.raster_path}")
    check_band_count(config, ds.RasterCount)

    bands = list(config.input_bands)
    arrays = [ds.GetRasterBand(b).ReadAsArray().astype("float32") for b in bands]
    stack = np.stack(arrays, axis=0) / float(config.divide_by)

    if config.use_ndvi:
        red = ds.GetRasterBand(config.red_band).ReadAsArray().astype("float32")
        nir = ds.GetRasterBand(config.nir_band).ReadAsArray().astype("float32")
        denom = nir + red
        ndvi = np.where(denom == 0, 0.0, (nir - red) / denom).astype("float32")
        if config.rescale_ndvi:
            ndvi = (ndvi + 1.0) / 2.0
        stack = np.concatenate([stack, ndvi[None, ...]], axis=0)

    geotransform = ds.GetGeoTransform()
    projection = ds.GetProjection()
    ds = None
    return stack, geotransform, projection


def _tiles(height, width, tile_size, overlap):
    """Yield (row0, col0, row1, col1) tile windows covering the image with overlap."""
    step = tile_size - overlap
    for row0 in range(0, height, step):
        for col0 in range(0, width, step):
            row1 = min(row0 + tile_size, height)
            col1 = min(col0 + tile_size, width)
            yield row0, col0, row1, col1
            if col1 == width:
                break
        if row1 == height:
            break


# The ResNet-based U-Net encoder downsamples by 2**5, so tile dimensions must be a
# multiple of 32 or the decoder's skip-connection concatenations mismatch in size.
_NETWORK_STRIDE = 32


def _pad_to_multiple(arr, multiple):
    """Pad a (C, H, W) array so H and W are multiples of ``multiple``.

    Padding is added on the bottom/right using edge replication. Returns the
    padded (contiguous) array plus the original (height, width) for later cropping.
    """
    import numpy as np

    _, height, width = arr.shape
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    return np.ascontiguousarray(arr), height, width


def _resolve_device_str(requested):
    """Resolve a device string ("auto"/"cpu"/"cuda") WITHOUT importing torch.

    Uses ``nvidia-smi`` (via :func:`core.dependencies.detect_cuda`) as a
    torch-free proxy for CUDA availability. Mirrors
    :func:`core.model_utils.resolve_device`'s fallback behaviour (falls back
    to CPU if no NVIDIA driver is detected, even when "cuda" is requested
    explicitly).
    """
    from .dependencies import detect_cuda

    if requested not in ("cuda", "auto"):
        return "cpu"
    return "cuda" if detect_cuda() is not None else "cpu"


def _run_models(stack, config, feedback):
    """Run all models tile-by-tile and average their 3-channel outputs.

    Returns a (3, H, W) float32 array: [mask, outlines, distance].

    The actual torch.jit.load + model forward passes run in a separate
    ``python3`` subprocess (:mod:`core._inference_worker`) — never inside this
    (QGIS-embedded) process. QGIS's embedded CPython has a reproducible
    heap-corruption abort somewhere in torch's JIT internals that a plain
    python3 process running the identical torch build + models never hits.
    See repo memory ``tcd-torch-jit-qgis-crash.md`` for the investigation.
    """
    import json
    import os
    import subprocess
    import sys
    import tempfile

    import numpy as np

    from .dependencies import _no_window_kwargs, python_executable

    device = _resolve_device_str(config.device)

    worker = os.path.join(os.path.dirname(__file__), "_inference_worker.py")
    # The directory containing the "dop_tree_delineation" package itself, so
    # the subprocess can `import dop_tree_delineation.core...`.
    plugin_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

    with tempfile.TemporaryDirectory(prefix="dop_infer_") as tmp:
        input_npy = os.path.join(tmp, "input.npy")
        output_npy = os.path.join(tmp, "output.npy")
        config_json = os.path.join(tmp, "config.json")

        np.save(input_npy, stack.astype("float32"))
        with open(config_json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "model_paths": list(config.model_paths),
                    "tile_size": config.tile_size,
                    "overlap": config.overlap,
                    "device": device,
                    "extra_sys_path": [plugin_root] + list(sys.path),
                },
                fh,
            )

        cmd = [python_executable(), worker, input_npy, config_json, output_npy]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            **_no_window_kwargs(),
        )

        log_lines = []
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            if line.startswith("PROGRESS "):
                parts = line.split()
                try:
                    done, total = int(parts[1]), max(int(parts[2]), 1)
                    if feedback is not None:
                        feedback.setProgress(int(90 * done / total))
                except (IndexError, ValueError):
                    pass
            else:
                log_lines.append(line)
            if feedback is not None and feedback.isCanceled():
                proc.terminate()
                break
        returncode = proc.wait()

        if feedback is not None and feedback.isCanceled():
            return np.zeros((3,) + stack.shape[1:], dtype="float32")

        if returncode != 0:
            tail = "\n".join(log_lines[-40:])
            raise RuntimeError(
                f"Inference subprocess failed (exit code {returncode}):\n{tail}"
            )

        return np.load(output_npy)


def _extract_polygons(outputs, config, geotransform, projection, feedback):
    """Watershed-based extraction of individual crown polygons.

    :returns: an in-memory OGR layer with georeferenced polygons.
    """
    import numpy as np
    from osgeo import gdal, ogr, osr
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    mask = outputs[0] > config.binary_threshold
    outlines = outputs[1]
    distance = outputs[2].copy()

    if config.sigma > 0:
        distance = ndi.gaussian_filter(distance, sigma=config.sigma)

    # Suppress ridges between adjacent crowns using the predicted outlines.
    distance = distance * (1.0 - np.clip(outlines, 0.0, 1.0))
    distance[~mask] = 0.0

    coordinates = peak_local_max(
        distance, min_distance=max(config.min_dist, 1), labels=mask
    )
    markers = np.zeros(distance.shape, dtype="int32")
    for idx, (r, c) in enumerate(coordinates, start=1):
        markers[r, c] = idx

    labels = watershed(-distance, markers, mask=mask)

    if feedback is not None:
        feedback.setProgress(95)

    # Write labels to an in-memory raster so GDAL can polygonize with georeferencing.
    driver = gdal.GetDriverByName("MEM")
    label_ds = driver.Create("", labels.shape[1], labels.shape[0], 1, gdal.GDT_Int32)
    label_ds.SetGeoTransform(geotransform)
    label_ds.SetProjection(projection)
    band = label_ds.GetRasterBand(1)
    band.WriteArray(labels)
    band.SetNoDataValue(0)

    srs = osr.SpatialReference()
    if projection:
        srs.ImportFromWkt(projection)
    mem_vector = ogr.GetDriverByName("Memory").CreateDataSource("polys")
    layer = mem_vector.CreateLayer("crowns", srs=srs, geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn("crown_id", ogr.OFTInteger))
    gdal.Polygonize(band, band, layer, 0, [], callback=None)

    label_ds = None
    return mem_vector, layer


def run_delineation(config, sink, feedback):
    """Run the full pipeline and write crown polygons into ``sink``.

    :param config: an :class:`InferenceConfig`.
    :param sink: a QgsFeatureSink (from the Processing algorithm) to receive features.
    :param feedback: a QgsProcessingFeedback / QgsFeedback for progress + cancellation.
    """
    from qgis.core import QgsFeature, QgsGeometry

    if feedback is not None:
        feedback.pushInfo("Reading input raster...")
    stack, geotransform, projection = _read_stack(config, feedback)

    if feedback is not None:
        feedback.pushInfo("Running U-Net inference...")
    outputs = _run_models(stack, config, feedback)
    if feedback is not None and feedback.isCanceled():
        return

    if feedback is not None:
        feedback.pushInfo("Extracting crown polygons...")
    mem_vector, layer = _extract_polygons(
        outputs, config, geotransform, projection, feedback
    )

    fields = output_fields()
    for ogr_feature in layer:
        geom = ogr_feature.GetGeometryRef()
        if geom is None:
            continue
        qgs_geom = QgsGeometry.fromWkt(geom.ExportToWkt())
        if qgs_geom.isEmpty():
            continue
        feat = QgsFeature(fields)
        feat.setGeometry(qgs_geom)
        feat["crown_id"] = ogr_feature.GetField("crown_id")
        feat["area"] = qgs_geom.area()
        sink.addFeature(feat)

    mem_vector = None
    if feedback is not None:
        feedback.setProgress(100)
