"""Processing provider that groups the plugin's algorithms."""

from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

from .algorithms.delineate_algorithm import DelineateTreeCrownsAlgorithm
from .constants import ALGORITHM_TITLE, LOGO_PATH, PROVIDER_ID


class DopTreeDelineationProvider(QgsProcessingProvider):
    """Provider exposing the DOP Tree Delineation algorithm in the Toolbox."""

    def loadAlgorithms(self):
        self.addAlgorithm(DelineateTreeCrownsAlgorithm())

    def id(self):
        return PROVIDER_ID

    def name(self):
        return ALGORITHM_TITLE

    def longName(self):
        return f"{ALGORITHM_TITLE} (U-Net)"

    def icon(self):
        return QIcon(LOGO_PATH)
