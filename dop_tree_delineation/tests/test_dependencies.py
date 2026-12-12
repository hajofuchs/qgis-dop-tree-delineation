"""Unit tests for the platform-agnostic parts of core.dependencies.

These tests do NOT require QGIS, torch or a network connection. Run with:

    python3 -m unittest discover -s dop_tree_delineation/tests

from the workspace root, or:

    python3 -m unittest tests.test_dependencies

from inside the dop_tree_delineation package directory.
"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

# Import core.dependencies whether tests run from the package dir or the repo root.
_PKG_DIR = Path(__file__).resolve().parent.parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

_spec = importlib.util.spec_from_file_location(
    "dop_dependencies", _PKG_DIR / "core" / "dependencies.py"
)
dependencies = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dependencies  # required for dataclass introspection
_spec.loader.exec_module(dependencies)


class RequirementDefinitionTests(unittest.TestCase):
    def test_torch_uses_cpu_index_and_binary_only(self):
        for req in dependencies.TORCH_REQUIREMENTS:
            self.assertIn(dependencies.TORCH_CPU_INDEX, req.pip_args)
            self.assertIn("--index-url", req.pip_args)
            self.assertIn("--only-binary=:all:", req.pip_args)

    def test_pypi_requirements_are_binary_only(self):
        for req in dependencies.PYPI_REQUIREMENTS:
            self.assertIn("--only-binary=:all:", req.pip_args)
            # Must NOT hard-pin the CPU torch index.
            self.assertNotIn(dependencies.TORCH_CPU_INDEX, req.pip_args)

    def test_all_requirements_is_union(self):
        self.assertEqual(
            set(dependencies.ALL_REQUIREMENTS),
            set(dependencies.TORCH_REQUIREMENTS) | set(dependencies.PYPI_REQUIREMENTS),
        )

    def test_scikit_image_imports_as_skimage(self):
        skimage = next(
            r for r in dependencies.ALL_REQUIREMENTS if r.pip_name == "scikit-image"
        )
        self.assertEqual(skimage.import_name, "skimage")


class InterpreterDiscoveryTests(unittest.TestCase):
    def test_python_executable_points_at_python(self):
        exe = dependencies.python_executable()
        self.assertTrue(exe)
        base = os.path.basename(exe).lower()
        self.assertTrue(base.startswith("python"))


class DepsDirTests(unittest.TestCase):
    def test_deps_dir_is_created_and_writable(self):
        d = dependencies.deps_dir()
        self.assertTrue(d.exists())
        self.assertTrue(os.access(d, os.W_OK))

    def test_ensure_on_path_is_idempotent_and_appends(self):
        dependencies.ensure_on_path()
        dependencies.ensure_on_path()
        d = str(dependencies.deps_dir())
        self.assertEqual(sys.path.count(d), 1)
        # Appended, so the interpreter's own packages (numpy) keep priority.
        self.assertNotEqual(sys.path[0], d)

    def test_siblings_with_other_numpy_major_are_ignored(self):
        current = dependencies.deps_dir()
        major = dependencies._numpy_major()
        other = "1" if major != "1" else "2"
        same = current.parent / f"dop_tree_delineation_deps_py00_np{major}"
        foreign = current.parent / f"dop_tree_delineation_deps_py00_np{other}"
        try:
            for d in (same, foreign):
                d.mkdir(exist_ok=True)
                (d / "marker.txt").write_text("x")
            siblings = dependencies._sibling_deps_dirs()
            self.assertIn(same, siblings)
            self.assertNotIn(foreign, siblings)
        finally:
            for d in (same, foreign):
                (d / "marker.txt").unlink(missing_ok=True)
                d.rmdir()


class NumpyPinTests(unittest.TestCase):
    def test_constraint_pins_interpreter_numpy(self):
        version = dependencies.qgis_numpy_version()
        args = dependencies.pip_constraint_args()
        if version is None:
            self.assertEqual(args, [])
            return
        self.assertEqual(args[0], "--constraint")
        with open(args[1], encoding="utf-8") as fh:
            self.assertEqual(fh.read().strip(), f"numpy=={version}")


class GroupingTests(unittest.TestCase):
    """The installer groups requirements by identical pip_args into one pip call."""

    def test_grouping_merges_torch_and_torchvision(self):
        groups: dict = {}
        for req in dependencies.ALL_REQUIREMENTS:
            groups.setdefault(req.pip_args, []).append(req.pip_name)

        torch_key = dependencies.TORCH_REQUIREMENTS[0].pip_args
        self.assertIn("torch", groups[torch_key])
        self.assertIn("torchvision", groups[torch_key])
        # torch group must not accidentally include PyPI-only packages.
        self.assertNotIn("numpy", groups[torch_key])


# --------------------------------------------------------------------------- #
# Model download helpers (network-free parts)
# --------------------------------------------------------------------------- #
_md_spec = importlib.util.spec_from_file_location(
    "dop_model_download", _PKG_DIR / "core" / "model_download.py"
)
model_download = importlib.util.module_from_spec(_md_spec)
sys.modules[_md_spec.name] = model_download
_md_spec.loader.exec_module(model_download)


class ModelDownloadTests(unittest.TestCase):
    def test_default_url_targets_owncloud_download_endpoint(self):
        self.assertIn("/download", model_download.DEFAULT_WEIGHTS_URL)
        self.assertIn("owncloud.gwdg.de", model_download.DEFAULT_WEIGHTS_URL)
        self.assertTrue(
            model_download.DEFAULT_WEIGHTS_URL.endswith(
                model_download.MODEL_SET_NAME + ".zip"
            )
        )

    def test_models_dir_is_created_and_writable(self):
        d = model_download.models_dir()
        self.assertTrue(d.exists())
        self.assertTrue(os.access(d, os.W_OK))

    def test_extract_models_flattens_and_filters(self):
        import tempfile
        import zipfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "weights.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("weights/model_a.pt", b"A")
                zf.writestr("weights/nested/model_b.pth", b"B")
                zf.writestr("weights/readme.txt", b"ignore me")

            dest = tmp_path / "out"
            dest.mkdir()
            extracted = model_download._extract_models(zip_path, dest, log=None)

            names = sorted(p.name for p in extracted)
            self.assertEqual(names, ["model_a.pt", "model_b.pth"])
            self.assertTrue((dest / "model_a.pt").is_file())
            self.assertTrue((dest / "model_b.pth").is_file())
            self.assertFalse((dest / "readme.txt").exists())


class InferenceDefaultsTests(unittest.TestCase):
    """Without scenario presets, the config defaults must fit 4-band aerial orthophotos."""

    def test_defaults_use_rgb_nir_and_ndvi(self):
        spec = importlib.util.spec_from_file_location(
            "dop_inference_cfg", _PKG_DIR / "core" / "inference.py"
        )
        # inference.py only needs stdlib at import time (heavy libs are lazy).
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        cfg = mod.InferenceConfig(raster_path="x.tif", model_paths=["m.pt"])
        self.assertEqual(cfg.input_bands, [1, 2, 3, 4])
        self.assertTrue(cfg.use_ndvi)
        self.assertEqual((cfg.red_band, cfg.nir_band), (1, 4))

    def test_rgb_raster_is_rejected_with_clear_message(self):
        spec = importlib.util.spec_from_file_location(
            "dop_inference_bands", _PKG_DIR / "core" / "inference.py"
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        cfg = mod.InferenceConfig(raster_path="x.tif", model_paths=["m.pt"])
        mod.check_band_count(cfg, 4)
        with self.assertRaisesRegex(ValueError, "has 3 band.*band 4 is required.*NIR"):
            mod.check_band_count(cfg, 3)

if __name__ == "__main__":
    unittest.main()
