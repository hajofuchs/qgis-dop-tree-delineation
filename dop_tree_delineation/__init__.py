"""DOP Tree Delineation QGIS plugin package.

A QGIS Processing plugin that wraps the AWF-GAUG/TreeCrownDelineation U-Net model
for individual tree crown delineation in high-resolution optical imagery.
"""


def classFactory(iface):  # noqa: N802 (QGIS API naming)
    """Entry point required by QGIS to load the plugin.

    :param iface: A QgisInterface instance provided by QGIS at runtime.
    """
    from .plugin import DopTreeDelineationPlugin

    return DopTreeDelineationPlugin(iface)
