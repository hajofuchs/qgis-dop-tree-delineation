<img src="dop_tree_delineation/DOP_Tree_Delineation_Logo.png" alt="DOP Tree Delineation logo" width="120" align="right">

# DOP Tree Delineation

QGIS plugin for **individual tree crown delineation in digital orthophotos (DOP)** and other
high-resolution RGB / RGB-NIR imagery. It runs the U-Net model of
[TreeCrownDelineation](https://github.com/AWF-GAUG/TreeCrownDelineation) (Freudenberg et al., 2022)
in tiles and writes the tree crowns as polygons.

- Processing algorithm **Delineate tree crowns** (Toolbox, Graphical Modeler, batch mode)
- Interactive panel: *Plugins → DOP Tree Delineation → DOP tree delineation panel…*
- Scenario presets for 8-bit aerial orthophotos (RGB / RGB-NIR, NDVI)
- Model ensembles (several TorchScript models are averaged)
- Built-in installer for PyTorch, torchvision, scipy and scikit-image (CPU or CUDA), isolated in
  the QGIS user profile and pinned to the numpy version shipped with QGIS
- Download of the pretrained weights (`tcd-20cm-RGBI-v1.0`, ~20 cm RGBI aerial imagery)

QGIS 3.28 or newer, including QGIS 4 (tested with QGIS 3.40, 3.44 and 4.4 on Windows).

## Installation

1. Download `dop_tree_delineation-<version>.zip` from the
   [releases](https://github.com/hajofuchs/qgis-dop-tree-delineation/releases).
2. QGIS: *Plugins → Manage and Install Plugins → Install from ZIP* → select the file → *Install Plugin*.
   The plugin is experimental: enable *Settings → Show also experimental plugins*.
3. *Plugins → DOP Tree Delineation → Check / install dependencies…*
4. *Plugins → DOP Tree Delineation → Download pretrained models…*

Usage, parameters, presets, dependency handling and troubleshooting are described in the
[plugin documentation](dop_tree_delineation/README.md).

## Repository layout

```
dop_tree_delineation/   the QGIS plugin (copy or link into <profile>/python/plugins/)
  algorithms/           Processing algorithm
  core/                 inference, dependency installer, model download, presets
  gui/                  interactive panel
  tests/                unit tests (no QGIS or PyTorch needed)
```

Run the unit tests from the repository root, e.g. in the OSGeo4W Shell:

```bat
python -m unittest discover -s dop_tree_delineation/tests -v
```

## License and citation

This plugin is released under the [MIT License](LICENSE).
© HAWK Forest Monitoring Lab (Hans Fuchs)

The upstream TreeCrownDelineation
code is MIT-licensed as well. If you use the plugin, please cite:

> Freudenberg, M., Magdon, P., Nölke, N. (2022). *Individual tree crown delineation in
> high-resolution remote sensing images based on U-Net.* Neural Computing and Applications.
> https://doi.org/10.1007/s00521-022-07640-4
