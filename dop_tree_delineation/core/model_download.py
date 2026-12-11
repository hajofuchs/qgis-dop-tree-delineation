"""Download & manage the pretrained TreeCrownDelineation model weights.

The upstream project publishes TorchScript weights as a single archive on GWDG
ownCloud. The public share exposes a direct download endpoint that returns
``TCD_weights.zip`` (verified: ``Content-Type: application/zip``).

This module downloads that archive into a writable folder inside the QGIS user
profile and extracts the model files (``*.pt`` / ``*.pth``). It uses only the
Python standard library (``urllib``) so it works without extra dependencies and
before PyTorch is installed.
"""

from __future__ import annotations

import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, List, Optional
from urllib.request import Request, urlopen

# Name of the model set; also used as the subfolder under ``models/``.
MODEL_SET_NAME = "tcd-20cm-RGBI-v1.0"

# Public GWDG ownCloud share for the pretrained weights (see upstream README).
# This is the direct download endpoint for the ``tcd-20cm-RGBI-v1.0.zip`` archive.
DEFAULT_WEIGHTS_URL = (
    "https://owncloud.gwdg.de/index.php/s/9cUza134XSOwZsB/download"
    "?path=%2F&files=" + MODEL_SET_NAME + ".zip"
)

MODEL_SUFFIXES = (".pt", ".pth")


def models_dir() -> Path:
    """Return the writable directory where model weights are stored.

    Weights are stored **inside the QGIS user profile**, NOT inside the plugin
    package. Storing them in the plugin dir (the previous behaviour) meant every
    plugin update / reinstall via the QGIS Plugin Manager — which deletes and
    re-extracts the plugin folder — wiped the (hundreds of MB) downloaded
    models. The profile location survives plugin reinstalls.

    Layout::

        <profile>/dop_tree_delineation_models/<MODEL_SET_NAME>/

    Falls back to ``~/.dop_tree_delineation/models`` when QGIS is not
    importable (e.g. unit tests). A one-time migration moves any models found
    in the legacy in-plugin ``models/`` folder to the new location.
    """
    base: Optional[str] = None
    try:
        from qgis.core import QgsApplication

        base = QgsApplication.qgisSettingsDirPath()
    except Exception:  # pragma: no cover - QGIS not available (e.g. unit tests)
        base = None

    if not base:
        base = os.path.join(os.path.expanduser("~"), ".dop_tree_delineation")

    path = Path(base) / "dop_tree_delineation_models"
    path.mkdir(parents=True, exist_ok=True)

    # One-time migration from the legacy in-plugin location so users who already
    # downloaded weights don't have to re-fetch them after this update.
    _migrate_legacy_models(path)
    return path


def _migrate_legacy_models(new_dir: Path) -> None:
    """Move models from the old in-plugin ``models/`` folder to ``new_dir``.

    Silent no-op when the legacy folder is absent or empty. Never raises.
    """
    try:
        legacy = Path(__file__).resolve().parents[1] / "models"
        if legacy == new_dir or not legacy.is_dir():
            return
        import shutil

        moved = 0
        for src in legacy.rglob("*"):
            if not src.is_file() or src.suffix.lower() not in MODEL_SUFFIXES:
                continue
            # Preserve the model-set subfolder structure under new_dir.
            rel = src.relative_to(legacy)
            dst = new_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.move(str(src), str(dst))
                moved += 1
        if moved:
            print(f"DOP Tree Delineation: migrated {moved} model file(s) to {new_dir}")
    except Exception:  # pragma: no cover - migration must never break loading
        pass


def available_models() -> List[Path]:
    """Return the model files already present in :func:`models_dir`."""
    d = models_dir()
    return sorted(
        p for p in d.rglob("*") if p.suffix.lower() in MODEL_SUFFIXES and p.is_file()
    )


def _extract_models(zip_path: Path, dest: Path,
                    log: Optional[Callable[[str], None]]) -> List[Path]:
    """Extract model files from ``zip_path`` into ``dest`` (flattened)."""
    extracted: List[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            if not member.lower().endswith(MODEL_SUFFIXES):
                continue
            # Flatten: write using the base name only, guarding against traversal.
            name = os.path.basename(member)
            if not name:
                continue
            out_path = dest / name
            with zf.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            extracted.append(out_path)
            if log:
                log(f"Extracted {name}")
    return extracted


def download_weights(
    url: str = DEFAULT_WEIGHTS_URL,
    log: Optional[Callable[[str], None]] = None,
    is_canceled: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[int], None]] = None,
) -> List[Path]:
    """Download the weights archive and extract the model files.

    :param url: download endpoint returning a ``.zip`` (or a direct ``.pt`` file).
    :param log: optional callback for human-readable log lines.
    :param is_canceled: optional callback; download aborts when it returns True.
    :param progress: optional callback receiving a 0..100 percentage.
    :returns: list of extracted model file paths.
    :raises RuntimeError: on download/extraction failure or if no models are found.
    """
    dest = models_dir() / MODEL_SET_NAME
    dest.mkdir(parents=True, exist_ok=True)
    if log:
        log(f"Downloading weights from {url}")

    request = Request(url, headers={"User-Agent": "QGIS-DopTreeDelineation"})
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".download")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    try:
        with urlopen(request) as response:  # nosec B310 - fixed https endpoint
            total = int(response.headers.get("Content-Length", 0) or 0)
            is_zip = "zip" in (response.headers.get("Content-Type", "").lower())
            disposition = response.headers.get("Content-Disposition", "")
            if disposition.lower().endswith('.zip"') or ".zip" in disposition.lower():
                is_zip = True

            downloaded = 0
            chunk_size = 1 << 20  # 1 MiB
            with open(tmp_path, "wb") as fh:
                while True:
                    if is_canceled and is_canceled():
                        raise RuntimeError("Download canceled.")
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress and total > 0:
                        progress(min(99, int(100 * downloaded / total)))

        if log:
            log(f"Downloaded {downloaded / (1 << 20):.1f} MiB")

        if is_zip or zipfile.is_zipfile(tmp_path):
            models = _extract_models(tmp_path, dest, log)
        else:
            # Treat as a single model file.
            out_path = dest / "tcd_model.pt"
            tmp_path.replace(out_path)
            tmp_path = out_path  # avoid deletion in finally
            models = [out_path]

        if not models:
            raise RuntimeError(
                "No model files (*.pt/*.pth) were found in the downloaded archive."
            )
        if progress:
            progress(100)
        if log:
            log(f"Installed {len(models)} model file(s) into {dest}")
        return models
    finally:
        try:
            if tmp_path.exists() and tmp_path.suffix == ".download":
                tmp_path.unlink()
        except OSError:
            pass


def make_download_task(url: str = DEFAULT_WEIGHTS_URL, on_log=None, on_done=None):
    """Create a QgsTask that downloads the weights in the background.

    Imported lazily so this module stays importable without QGIS.
    """
    from qgis.core import QgsTask

    class DownloadModelsTask(QgsTask):
        def __init__(self):
            super().__init__("Download DOP Tree Delineation models",
                             QgsTask.CanCancel)
            self._models: List[Path] = []
            self._error: Optional[str] = None

        def run(self):
            try:
                self._models = download_weights(
                    url=url,
                    log=on_log,
                    is_canceled=self.isCanceled,
                    progress=self.setProgress,
                )
                return bool(self._models) and not self.isCanceled()
            except Exception as exc:  # noqa: BLE001 - report to finished()
                self._error = str(exc)
                return False

        def finished(self, result):
            if on_done:
                on_done(bool(result), self._models, self._error)

    return DownloadModelsTask()
