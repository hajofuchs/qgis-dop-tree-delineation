"""Bullet-proof dependency management for Windows 11 (CPU-only) and other platforms.

Design goals (modelled after the EnMAP-Box dependency installer):

* **Never build from source.** PyTorch is installed from the official CPU wheel
  index (``https://download.pytorch.org/whl/cpu``) with ``--only-binary=:all:``.
* **No permission problems.** Packages are installed with ``pip --target`` into a
  writable directory inside the QGIS *user profile* (never into a read-only
  ``C:\\Program Files`` QGIS installation). That directory is appended to
  ``sys.path`` so QGIS's own packages (especially numpy) always take priority.
* **Never replace QGIS's numpy.** pip is constrained to the numpy version bundled
  with QGIS, so only builds compatible with it are installed into the target dir.
* **No flashing console windows on Windows.** ``subprocess`` is launched with
  ``CREATE_NO_WINDOW``.
* **Robust interpreter discovery.** On QGIS-for-Windows ``sys.executable`` is
  ``qgis-bin.exe``; the real interpreter is found via ``sys.exec_prefix``.

The public entry points are :func:`ensure_on_path`, :func:`missing_packages`,
:func:`install_missing` and the :class:`InstallDependenciesTask` QgsTask.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import site
import subprocess  # nosec B404 - we only call the local python/pip
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional


# --------------------------------------------------------------------------- #
# Requirement definitions
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Requirement:
    """A single pip requirement plus the name used to ``import`` it."""

    pip_name: str
    import_name: str
    # Extra pip arguments specific to this requirement (e.g. the CPU wheel index).
    pip_args: tuple = field(default_factory=tuple)


# PyTorch + torchvision are always installed from an official PyTorch wheel
# index (CPU or CUDA) with ``--only-binary=:all:`` so nothing is built from
# source. The concrete index is chosen at *install time* by
# :func:`torch_index_url` — CPU when no NVIDIA driver is detected, otherwise
# the closest CUDA index supported by the driver. Everything else is a plain
# PyPI wheel.
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

# torch/torchvision are constrained to the 2.5.x/2.6.x line
# (``>=2.5.1,<2.7`` / ``>=0.20.1,<0.22``).
# NOTE: the previous exact 2.5.1 pin was based on a DISPROVEN theory — pinning
# below 2.6 does NOT avoid the QGIS munmap_chunk() heap-corruption abort in
# ``torch::jit::SourceImporterImpl::attributeAssignmentSpecialHandlingHack``:
# that function (and the crash) exists in 2.5.1 too (verified via `nm -C` and
# a reproduced coredump). The actual fix is that ``torch.jit.load`` and all
# model forward passes now run in an isolated ``python3`` subprocess (see
# core/_inference_worker.py), never inside QGIS's own embedded process, which
# is immune to this bug regardless of torch version.
# The exclusive ceiling is 2.7 because torch >= 2.7 is built against
# numpy 2.x and its wheels only exist on cu126/cu128+ — installing that on a
# numpy-1.x QGIS host (Ubuntu 22 / QGIS 3.40.x) segfaults at import time.
# A floor/ceiling RANGE (not an exact pin) is used because torch 2.6.0 has NO
# cu121 wheel at all (verified via `pip index versions torch --index-url
# .../cu121`) — an exact pin would hard-fail for any driver that maps to the
# cu121 index; pip gracefully resolves to the newest version each index
# actually publishes (2.6.0 on cu124/cu118, 2.5.1 on cu121) instead.
# See repo memory tcd-torch-jit-qgis-crash.md for the full investigation.
TORCH_VERSION = "2.5.1"
TORCH_VERSION_CEILING = "2.7"
TORCHVISION_VERSION = "0.20.1"
TORCHVISION_VERSION_CEILING = "0.22"

# Ordered newest -> oldest. Each entry is (min_driver_cuda_major, minor, url,
# label). The first entry whose (major, minor) is <= driver-reported CUDA is
# picked. Only indexes that publish torch versions within the >=2.5.1,<2.7
# range are listed: cu126/cu128 ship numpy-2-ABI torch (>= 2.7) and must not
# appear here, or a numpy-1.x QGIS host would get a wheel that segfaults at
# import time (see TORCH_VERSION comment above).
_TORCH_CUDA_INDEXES = [
    (12, 4, "https://download.pytorch.org/whl/cu124", "CUDA 12.4"),
    (12, 1, "https://download.pytorch.org/whl/cu121", "CUDA 12.1"),
    (11, 8, "https://download.pytorch.org/whl/cu118", "CUDA 11.8"),
]

# import_name -> pip_name for torch stack. The pip index used is chosen
# dynamically by torch_index_url() when the installer runs.
_TORCH_PIP_NAMES: List[str] = ["torch", "torchvision"]
_TORCH_IMPORT_NAMES: List[str] = ["torch", "torchvision"]

# Pip specifiers used at install time (a floor/ceiling range, not an exact
# pin — see the comment on TORCH_VERSION above). Keyed by the bare pip name
# so the missing-package matching in install_missing keeps working.
_TORCH_PIP_SPECS = {
    "torch": f"torch>={TORCH_VERSION},<{TORCH_VERSION_CEILING}",
    "torchvision": f"torchvision>={TORCHVISION_VERSION},<{TORCHVISION_VERSION_CEILING}",
}

# Pure-Python / manylinux+win wheels from PyPI (all ship binary wheels).
# numpy is intentionally excluded: QGIS bundles its own numpy (1.26.4 on QGIS
# 3.40.x, 2.x on newer releases). Installing a separate copy would shadow the
# QGIS-bundled one and break other plugins such as EnMapBox.
PYPI_REQUIREMENTS: List[Requirement] = [
    Requirement("scipy", "scipy", pip_args=("--only-binary=:all:",)),
    Requirement("scikit-image", "skimage", pip_args=("--only-binary=:all:",)),
]


def torch_requirements(index_url: str) -> List[Requirement]:
    """Build the torch/torchvision Requirement list for the given wheel index."""
    pip_args = ("--index-url", index_url, "--only-binary=:all:")
    return [
        Requirement(pip, imp, pip_args=pip_args)
        for pip, imp in zip(_TORCH_PIP_NAMES, _TORCH_IMPORT_NAMES)
    ]


# For missing-package detection we only need the import names, so the concrete
# index url doesn't matter here — use CPU as a placeholder.
TORCH_REQUIREMENTS: List[Requirement] = torch_requirements(TORCH_CPU_INDEX)
ALL_REQUIREMENTS: List[Requirement] = TORCH_REQUIREMENTS + PYPI_REQUIREMENTS


# --------------------------------------------------------------------------- #
# CUDA detection
# --------------------------------------------------------------------------- #
def _parse_nvidia_smi_cuda_version(output: str) -> Optional[tuple]:
    """Return (major, minor) parsed from an ``nvidia-smi`` header, or None."""
    # The header line looks like: "... CUDA Version: 12.4 ..."
    import re

    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", output)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def detect_cuda() -> Optional[tuple]:
    """Return (major, minor) of the driver-supported CUDA version, or None.

    Uses ``nvidia-smi`` which is installed with every NVIDIA driver on both
    Windows and Linux; no CUDA toolkit or torch is required. Returns None when
    no NVIDIA driver is present or ``nvidia-smi`` fails.
    """
    import shutil

    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        result = subprocess.run(  # nosec B603 - fixed exe from PATH, no shell
            [exe],
            capture_output=True,
            text=True,
            timeout=10,
            **_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return _parse_nvidia_smi_cuda_version(result.stdout or "")


def torch_index_url() -> tuple:
    """Return (index_url, label) for the PyTorch wheel index to use.

    * If the ``TCD_TORCH_INDEX`` environment variable is set, it wins (allows
      users to force e.g. ``cu118`` or the CPU index).
    * Otherwise, if an NVIDIA driver is detected via ``nvidia-smi``, pick the
      newest CUDA index the driver supports.
    * Otherwise, fall back to the CPU index.
    """
    override = os.environ.get("TCD_TORCH_INDEX", "").strip()
    if override:
        return override, f"override ({override})"

    cuda = detect_cuda()
    if cuda is None:
        return TORCH_CPU_INDEX, "CPU (no NVIDIA driver detected)"

    for maj, minr, url, label in _TORCH_CUDA_INDEXES:
        if (cuda[0], cuda[1]) >= (maj, minr):
            return url, f"{label} (driver reports CUDA {cuda[0]}.{cuda[1]})"

    # Driver too old for any published CUDA wheel index — fall back to CPU.
    return (
        TORCH_CPU_INDEX,
        f"CPU (driver CUDA {cuda[0]}.{cuda[1]} is older than any PyTorch CUDA wheel)",
    )


# --------------------------------------------------------------------------- #
# Install location (writable, inside the QGIS user profile)
# --------------------------------------------------------------------------- #
def _numpy_major() -> str:
    """Major version of the numpy QGIS provides, or ``"unknown"``."""
    try:
        import numpy as _np
        return _np.__version__.split(".")[0]
    except ImportError:
        return "unknown"


def deps_dir() -> Path:
    """Return the writable directory used as pip ``--target``.

    Uses the QGIS user profile (always writable) so we never try to write into a
    read-only QGIS installation under ``C:\\Program Files``.

    The directory name includes the Python major.minor version **and** the numpy
    major version so that packages compiled against numpy 1.x (QGIS 3.40) and
    numpy 2.x (QGIS 3.42+) are kept in separate directories and never mixed.
    """
    base: Optional[str] = None
    try:
        from qgis.core import QgsApplication

        base = QgsApplication.qgisSettingsDirPath()
    except Exception:  # pragma: no cover - QGIS not available (e.g. unit tests)
        base = None

    if not base:
        base = os.path.join(os.path.expanduser("~"), ".dop_tree_delineation")

    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    dir_name = f"dop_tree_delineation_deps_{py_tag}_np{_numpy_major()}"
    path = Path(base) / "python" / dir_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sibling_deps_dirs() -> List[Path]:
    """Return other ``dop_tree_delineation_deps_py*_np<major>`` dirs in the profile.

    Used as a fallback when the user upgrades QGIS and the Python tag in
    :func:`deps_dir` changes, leaving a fresh (empty) target dir even though
    torch/torchvision are still installed under the previous tag. Without this
    fallback the plugin would falsely report "Required packages are missing"
    after every such QGIS upgrade.

    Only directories built for the **same numpy major version** are returned:
    wheels from a ``_np2`` dir may require numpy 2.x and must never be loaded
    on a numpy-1.x QGIS (and vice versa). Empty dirs and the current
    :func:`deps_dir` are excluded.
    """
    current = deps_dir()
    parent = current.parent
    if not parent.is_dir():
        return []
    np_suffix = f"_np{_numpy_major()}"
    siblings: List[Path] = []
    for entry in parent.iterdir():
        if not entry.is_dir():
            continue
        if not entry.name.startswith("dop_tree_delineation_deps_"):
            continue
        if not entry.name.endswith(np_suffix):
            continue
        if entry == current:
            continue
        # Skip obviously-empty legacy dirs.
        try:
            if not any(entry.iterdir()):
                continue
        except OSError:
            continue
        siblings.append(entry)
    return siblings


def ensure_on_path() -> None:
    """Append the dependency directory(ies) to ``sys.path`` (idempotent).

    Appending (not prepending) ensures that QGIS's own packages — especially
    numpy — are found first, so plugin deps never shadow the QGIS core
    environment. Call this at plugin start-up before importing torch.

    Sibling dependency dirs from earlier Python tags (same numpy major) are
    appended as a last-resort fallback so a QGIS upgrade doesn't force a torch
    re-download. If a legacy wheel turns out to be ABI-incompatible, the user
    can still reinstall via the plugin's "Check / install dependencies…" menu.
    """
    d = str(deps_dir())
    if d not in sys.path:
        sys.path.append(d)
    for sibling in _sibling_deps_dirs():
        s = str(sibling)
        if s not in sys.path:
            sys.path.append(s)


# --------------------------------------------------------------------------- #
# Interpreter discovery
# --------------------------------------------------------------------------- #
def python_executable() -> str:
    """Return the path to the Python interpreter that runs QGIS.

    On QGIS-for-Windows ``sys.executable`` is ``qgis-bin.exe``; the actual
    interpreter lives in ``sys.exec_prefix``.
    """
    exe = sys.executable
    if exe and os.path.basename(exe).lower().startswith("python"):
        return exe

    candidates = []
    if sys.platform == "win32":
        candidates += [
            os.path.join(sys.exec_prefix, "python3.exe"),
            os.path.join(sys.exec_prefix, "python.exe"),
            os.path.join(os.path.dirname(exe), "python3.exe"),
            os.path.join(os.path.dirname(exe), "python.exe"),
        ]
    else:
        candidates += [
            os.path.join(sys.exec_prefix, "bin", "python3"),
            os.path.join(sys.exec_prefix, "bin", "python"),
        ]

    for c in candidates:
        if os.path.isfile(c):
            return c
    # Last resort: whatever sys.executable is (works on Linux/macOS).
    return exe


def _no_window_kwargs() -> dict:
    """subprocess kwargs that suppress a console window on Windows."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


# --------------------------------------------------------------------------- #
# numpy pin (keep pip from pulling numpy 2.x into a numpy-1.x QGIS)
# --------------------------------------------------------------------------- #
def qgis_numpy_version() -> Optional[str]:
    """Return the version of the numpy shipped with QGIS, or None if there is none.

    Only the interpreter's own site-packages are searched (not the user site or
    the plugin's deps dir), so a numpy that pip previously put there cannot be
    mistaken for QGIS's numpy.
    """
    try:
        search_paths = [p for p in site.getsitepackages() if os.path.isdir(p)]
    except Exception:
        search_paths = []
    for path in search_paths:
        try:
            for dist in importlib.metadata.distributions(name="numpy", path=[path]):
                return dist.version
        except Exception:
            continue
    return None


def pip_constraint_args() -> List[str]:
    """pip arguments that pin numpy to the version shipped with QGIS.

    ``pip --target`` ignores already installed packages, so without the pin it
    resolves the newest releases (e.g. scipy 1.18, torchvision's numpy
    dependency) and puts numpy 2.x and numpy-2-only builds into
    :func:`deps_dir`, even on QGIS versions that bundle numpy 1.x.
    """
    version = qgis_numpy_version()
    if not version:
        return []
    path = os.path.join(tempfile.gettempdir(), f"dop_constraints_numpy{version}.txt")
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"numpy=={version}\n")
    except OSError:
        return []
    return ["--constraint", path]


# --------------------------------------------------------------------------- #
# Install-state checks
# --------------------------------------------------------------------------- #
def is_installed(import_name: str) -> bool:
    """Return True if ``import_name`` can be imported from the current environment."""
    ensure_on_path()
    try:
        return importlib.util.find_spec(import_name) is not None
    except Exception:  # pragma: no cover - broken partial installs
        return False


def missing_packages() -> List[Requirement]:
    """Return the requirements that are not importable yet."""
    ensure_on_path()
    return [r for r in ALL_REQUIREMENTS if not is_installed(r.import_name)]


# --------------------------------------------------------------------------- #
# pip invocation
# --------------------------------------------------------------------------- #
def _run_pip(args: List[str], log: Optional[Callable[[str], None]] = None) -> bool:
    """Run ``python -m pip <args>`` and stream output to ``log``. Returns success."""
    cmd = [python_executable(), "-m", "pip", *args]
    if log:
        log("$ " + " ".join(cmd))

    process = subprocess.Popen(  # nosec B603 - fixed interpreter + pip, no shell
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        **_no_window_kwargs(),
    )
    assert process.stdout is not None
    for line in process.stdout:
        if log:
            log(line.rstrip())
    process.wait()
    success = process.returncode == 0
    if log:
        log(f"[exit code {process.returncode}]")
    return success


def install_missing(
    log: Optional[Callable[[str], None]] = None,
    is_canceled: Optional[Callable[[], bool]] = None,
    upgrade_pip: bool = True,
) -> bool:
    """Install every missing requirement into :func:`deps_dir`.

    :param log: optional callback receiving human-readable log lines.
    :param is_canceled: optional callback; installation stops when it returns True.
    :param upgrade_pip: ensure a recent pip first (needed for modern wheel tags).
    :returns: True if all required packages are importable afterwards.
    """
    ensure_on_path()
    target = str(deps_dir())

    if upgrade_pip:
        # Upgrade pip *for the user*, not into --target, so wheel-tag support is current.
        _run_pip(["install", "--user", "--upgrade", "pip"], log=log)

    missing = missing_packages()
    if not missing:
        if log:
            log("All dependencies are already installed.")
        return True

    # Decide which PyTorch wheel index to use (CPU vs CUDA) and rewrite the
    # torch/torchvision requirements accordingly. Everything else keeps its
    # original pip_args (plain PyPI).
    index_url, index_label = torch_index_url()
    if log:
        log(f"Selected PyTorch wheel index: {index_label} -> {index_url}")
    torch_names = set(_TORCH_PIP_NAMES)
    resolved = []
    for req in missing:
        if req.pip_name in torch_names:
            resolved.append(
                Requirement(
                    # Carry the exact ``==`` pin as the pip argument while the
                    # import-based detection still uses the bare import name.
                    _TORCH_PIP_SPECS.get(req.pip_name, req.pip_name),
                    req.import_name,
                    pip_args=("--index-url", index_url, "--only-binary=:all:"),
                )
            )
        else:
            resolved.append(req)

    # Group by identical pip_args so torch/torchvision share one index call.
    groups: dict = {}
    for req in resolved:
        groups.setdefault(req.pip_args, []).append(req.pip_name)

    constraint_args = pip_constraint_args()
    if log:
        log(f"Pinning numpy to the QGIS version: {qgis_numpy_version() or 'not found (no pin)'}")

    ok = True
    for pip_args, names in groups.items():
        if is_canceled and is_canceled():
            if log:
                log("Installation canceled.")
            return False
        args = [
            "install",
            "--target", target,
            "--upgrade",
            "--no-cache-dir",
            *constraint_args,
            *pip_args,
            *names,
        ]
        if not _run_pip(args, log=log):
            ok = False
            if log:
                log(f"Failed to install: {', '.join(names)}")

    ensure_on_path()
    still_missing = missing_packages()
    if still_missing and log:
        log("Still missing: " + ", ".join(r.pip_name for r in still_missing))
    return ok and not still_missing


# --------------------------------------------------------------------------- #
# QgsTask wrapper (keeps the QGIS UI responsive during install)
# --------------------------------------------------------------------------- #
def make_install_task(on_log=None, on_done=None):
    """Create a QgsTask that installs missing dependencies in the background.

    Imported lazily so this module stays importable without QGIS.
    """
    from qgis.core import QgsTask

    class InstallDependenciesTask(QgsTask):
        def __init__(self):
            super().__init__("Install DOP Tree Delineation dependencies",
                             QgsTask.CanCancel)
            self._success = False

        def run(self):
            def log(line: str):
                if on_log:
                    on_log(line)
            self._success = install_missing(
                log=log, is_canceled=self.isCanceled
            )
            return self._success and not self.isCanceled()

        def finished(self, result):
            if on_done:
                on_done(bool(result))

    return InstallDependenciesTask()
