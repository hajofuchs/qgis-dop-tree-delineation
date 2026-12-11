# DOP Tree Delineation — QGIS Plugin

A QGIS Processing plugin that wraps the
[AWF-GAUG/TreeCrownDelineation](https://github.com/AWF-GAUG/TreeCrownDelineation)
U-Net model (Freudenberg et al., 2022) for **individual tree crown delineation** in
high-resolution optical imagery (e.g.  aerial digital orthophotos (DOP) RGB/RGB-NIR or WorldView-3).


## Features

- **Delineate tree crowns** Processing algorithm (Toolbox, Modeler, batch).
- Tiled PyTorch inference with overlap to bound memory on large scenes.
- Optional **NDVI** band, configurable red/NIR indices, input scaling.
- Model **ensembling** (average multiple TorchScript models).
- Watershed polygon extraction from the model's mask / outline / distance outputs.
- Background execution via `QgsTask` — QGIS stays responsive during inference.

## Compatibility

| QGIS version | numpy | Python | Status |
|---|---|---|---|
| 3.28 – 3.40.x | 1.26.4 | 3.12 | ✅ supported |
| 3.42+ | 2.x | 3.12 | ✅ supported |

numpy is **not** installed by this plugin — it is provided by QGIS itself. The
plugin's dependency installer detects the numpy major version at install time and
places all compiled wheels in a **separate, isolated directory** per numpy ABI, so
upgrading QGIS never causes wheels compiled against the old numpy to be loaded.

## Dependency isolation

Packages are installed via `pip --target` into a writable sub-directory of the
**QGIS user profile**:

```
<profile>/python/dop_tree_delineation_deps_py312_np1/   ← numpy 1.x (QGIS ≤ 3.40)
<profile>/python/dop_tree_delineation_deps_py312_np2/   ← numpy 2.x (QGIS ≥ 3.42)
```

That directory is **appended** (not prepended) to `sys.path`, so QGIS's own packages —
especially numpy — always take priority. This prevents conflicts with other plugins
such as EnMapBox.

In addition, pip is **constrained to the numpy version bundled with QGIS**
(`--constraint numpy==<QGIS numpy>`). Without it, `pip --target` ignores the installed
numpy and would put numpy 2.x (pulled in by the newest scipy / torchvision) into the
`_np1` directory on QGIS 3.40. With the pin, pip selects builds compatible with
QGIS's numpy (e.g. scipy 1.17.x on QGIS 3.40). Fallback directories from other
QGIS versions are only used if they were built for the same numpy major version.

## Installation

### From ZIP (local build)

Because this version contains local changes not yet published to the QGIS Plugin
Repository, install from the zip archive:

1. **Plugins → Manage and Install Plugins → Install from ZIP**
2. Select `dop_tree_delineation-0.1.1.zip`
3. Click **Install Plugin**

### Python dependencies

The plugin needs these packages (all installed **CPU-only**, no CUDA):

| Package | Provided by |
|---|---|
| GDAL | QGIS (built-in) |
| numpy | QGIS (built-in) |
| `torch`, `torchvision` | installed by plugin built-in installer |
| `scipy`, `scikit-image` | installed by plugin built-in installer |

#### Option A — Built-in CPU-only installer (recommended)

The plugin ships a built-in installer that fetches CPU-only wheels from the official
PyTorch index (no CUDA, no admin rights needed). To trigger it:

**Plugins → DOP Tree Delineation → Check / install dependencies…**

If dependencies are missing on first load, a message bar button appears automatically.

#### Option B — Manual install (OSGeo4W Shell / terminal)

Install into the plugin's directory in the QGIS profile (never into the QGIS
installation itself) and pin numpy to the QGIS version. First check the QGIS numpy
version with `python -c "import numpy; print(numpy.__version__)"` and adapt
`numpy==…` and the `_np1` / `_np2` suffix accordingly (example: QGIS 3.40, numpy 1.26.4).

**Windows (OSGeo4W Shell):**

```bat
set DOP_DEPS=%APPDATA%\QGIS\QGIS3\profiles\default\python\dop_tree_delineation_deps_py312_np1
python -m pip install --target "%DOP_DEPS%" "numpy==1.26.4" "torch>=2.5.1,<2.7" "torchvision>=0.20.1,<0.22" --index-url https://download.pytorch.org/whl/cpu --only-binary=:all:
python -m pip install --target "%DOP_DEPS%" "numpy==1.26.4" scipy scikit-image --only-binary=:all:
```

**Linux / macOS** (use the Python that QGIS uses):

```bash
DOP_DEPS=~/.local/share/QGIS/QGIS3/profiles/default/python/dop_tree_delineation_deps_py312_np1
python3 -m pip install --target "$DOP_DEPS" "numpy==1.26.4" "torch>=2.5.1,<2.7" "torchvision>=0.20.1,<0.22" --index-url https://download.pytorch.org/whl/cpu --only-binary=:all:
python3 -m pip install --target "$DOP_DEPS" "numpy==1.26.4" scipy scikit-image --only-binary=:all:
```

> Do **not** install or upgrade numpy (or scipy) in the QGIS Python environment itself —
> QGIS provides them. A numpy 2.x copy can break QGIS and other plugins (e.g. EnMAP-Box)
> that depend on the QGIS-bundled numpy. The `numpy==…` above only pins the version pip
> resolves against; QGIS's own numpy is still loaded first.

If PyTorch is missing at runtime, the algorithm raises a clear error message with the
exact menu path to run the installer.

If your profiles live in a **non-standard location** (e.g. a portable install), point
`--profiles-path` at the folder that contains the profile directories:

```bash
python install_qgis_dependencies.py --plugin dop_tree_delineation \
    --profiles-path "D:\QGIS-portable\profiles" --profile fieldwork
```

**From the QGIS Python Console** (`Plugins → Python Console`), which always targets the
active profile automatically:

```python
import runpy, sys
sys.argv = ["install_qgis_dependencies.py", "--plugin", "dop_tree_delineation"]
runpy.run_path(r"C:\path\to\FH\install_qgis_dependencies.py", run_name="__main__")
```

Replace the path with the real location of the script. After it finishes, **restart
QGIS** so the `startup.py` puts the new packages on `sys.path` for the plugin.

## Installation

1. Copy the `dop_tree_delineation/` folder into your QGIS plugins directory:
   - Linux: `~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/`
   - Windows: `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\`
   - macOS: `~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/`
2. Restart QGIS and enable **DOP Tree Delineation** in *Plugins → Manage and Install Plugins*.
3. Find the algorithm under *Processing Toolbox → DOP Tree Delineation → Segmentation*.

## Install & test on Windows 11 (step by step)

1. **Copy the plugin.** The importable package is the inner `dop_tree_delineation/`
   folder (the one containing `metadata.txt`). Copy it to your profile's plugins folder.
   From a normal Command Prompt (adjust the source path):

   ```bat
   xcopy /E /I "C:\path\to\FH\dop_tree_delineation" "%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\dop_tree_delineation"
   ```

   The result must be `…\plugins\dop_tree_delineation\metadata.txt`. Tip: paste
   `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins` into the Explorer address bar.

2. **Enable it.** Start QGIS → *Plugins → Manage and Install Plugins…*. Turn on
   *Settings → Show also experimental plugins*, then tick **DOP Tree Delineation**.
   Startup/import errors appear in the Python Console (`Ctrl+Alt+P`).

3. **Install dependencies.** *Plugins → DOP Tree Delineation → Check / install
   dependencies…* and confirm. With **QPIP** installed this opens QPIP's dialog to
   install `torch`, `torchvision`, `scipy` and `scikit-image`; otherwise the built-in
   CPU-only installer puts them into your writable user profile (no admin needed).

4. **Download the model.** *Plugins → DOP Tree Delineation → Download pretrained
   models…* → confirm.

5. **Run it.** Either open *Plugins → DOP Tree Delineation → DOP tree delineation
   panel…* (pick a raster, a model or **…** to browse a custom `.pt`, a scenario preset,
   then **Run delineation**; **Cancel** stops it), or use *Processing Toolbox → DOP
   Tree Delineation → Segmentation → Delineate tree crowns*.

6. **Run the unit tests.** Open the **OSGeo4W Shell** (installed with QGIS) so you use
   QGIS's Python, then:

   ```bat
   cd /d "C:\path\to\FH"
   python -m unittest dop_tree_delineation.tests.test_dependencies -v
   ```

   The tests need neither QGIS nor PyTorch, so any Python 3 works too.

**Troubleshooting (Windows):**

- *Import fails right after installing deps:* restart QGIS so the
  `…\python\dop_tree_delineation_deps` target folder is on `sys.path` (the plugin also
  prepends it at startup).
- *Do not run QGIS as administrator* — the installer targets your user profile, which is
  writable even when QGIS lives under `C:\Program Files`.
- *Check the interpreter:* in the Python Console run `import sys; print(sys.exec_prefix)`.
- *See detailed errors:* Python Console, or *View → Panels → Log Messages → Python warnings*.

## Getting model weights

Run **Plugins → DOP Tree Delineation → Download pretrained models…**

This downloads the official TreeCrownDelineation weights archive (`TCD_weights.zip`)
from the upstream GWDG ownCloud share, extracts the TorchScript model files
(`*.pt` / `*.pth`) into a `models/` folder inside the installed plugin
(`dop_tree_delineation/models/`), and the **Delineate tree crowns** algorithm then
pre-selects the first model automatically.

> **These pretrained weights are for aerial digtal orthophotos only.** The archive
> (`tcd-20cm-RGBI-v1.0`) was trained on ~20 cm RGBI aerial imagery, so it matches the
> *Aerial photo – RGB* / *Aerial photo – RGB-NIR* scenario presets. For other sensors
> or resolutions (e.g. satellite imagery) you will need to supply your own model via
> the **Model file(s)** parameter.

You can also download the archive manually from the
[upstream share](https://owncloud.gwdg.de/index.php/s/9cUza134XSOwZsB) and point the
algorithm's **Model file(s)** parameter at one or more `.pt` files. Select multiple
files (separated by `;`) to ensemble them.

## Parameters

| Parameter | Meaning |
|---|---|
| Input raster | RGB or RGB-NIR image |
| Model file(s) | TorchScript `.pt` model(s); multiple = ensemble |
| Scenario preset | One-click configuration for a given image type (see below) |
| Red / NIR band | Band indices used to compute NDVI |
| Append NDVI | Concatenate NDVI to the input stack |
| Rescale NDVI | Map NDVI from −1..1 to 0..1 |
| Divide input by | Scale factor (e.g. 255 for 8-bit) |
| Min distance | Minimum spacing between crown seeds (pixels) |
| Gaussian sigma | Smoothing of the distance transform |
| Label / binary threshold | Thresholds for mask/marker generation |
| Tile size / overlap | Tiling for memory-bounded inference |
| Compute device | auto / cpu / cuda |

### Scenario presets (GUI)

The **Scenario preset** dropdown pre-configures the key options. Any preset other
than *Custom* overrides the NDVI / band / input-scaling / min-distance / smoothing
options at run time (the applied values are printed to the algorithm log):

| Preset | Bands | NDVI | Divide by | Min dist | Sigma |
|---|---|---|---|---|---|
| Custom | dialog values | dialog | dialog | dialog | dialog |
| Aerial photo – RGB (~5–15 cm, 8-bit) | 1,2,3 | off | 255 | 7 | 2.0 |
| Aerial photo – RGB-NIR (~5–15 cm, 8-bit) | 1,2,3,4 | on | 255 | 7 | 2.0 |

### Example: aerial photographs

1. Run **Plugins → DOP Tree Delineation → Download pretrained models…**.
2. Load your 8-bit aerial orthophoto (e.g. 10 cm RGB or RGB-NIR).
3. Open **Processing Toolbox → DOP Tree Delineation → Segmentation → Delineate tree crowns**.
4. Set **Scenario preset** to *Aerial photo – RGB* (3-band) or *Aerial photo – RGB-NIR* (4-band).
5. The model is pre-selected if you downloaded it; click **Run**. Crown polygons are
   added to the project with `crown_id` and `area` attributes.

## Project structure

```
dop_tree_delineation/
├── __init__.py                 # classFactory entry point
├── metadata.txt                # QGIS plugin metadata
├── plugin.py                   # registers the Processing provider
├── provider.py                 # QgsProcessingProvider
├── algorithms/
│   ├── __init__.py
│   └── delineate_algorithm.py  # "Delineate tree crowns" algorithm
├── gui/
│   ├── __init__.py
│   └── delineation_dock.py     # interactive dock: raster + model + preset + run
└── core/
    ├── __init__.py
    ├── dependencies.py         # bullet-proof CPU-only dependency installer
    ├── inference.py            # tiled inference + polygon extraction (GUI-agnostic)
    ├── inference_task.py       # QgsTask wrapper for the interactive path
    ├── model_download.py       # download & extract pretrained weights
    ├── model_utils.py          # TorchScript model loading / device resolution
    └── presets.py              # shared scenario presets (algorithm + dock)
```

## License & citation

This plugin is released under the MIT License (see `LICENSE` in the
[repository](https://github.com/hajofuchs/qgis-dop-tree-delineation)). 
© HAWK Forest Monitoring Lab (Hans Fuchs)

The upstream method
is MIT-licensed as well. If you use this work, please cite:

> Freudenberg, M., Magdon, P., Nölke, N. (2022). *Individual tree crown delineation in
> high-resolution remote sensing images based on U-Net.* Neural Computing and
> Applications. https://doi.org/10.1007/s00521-022-07640-4
