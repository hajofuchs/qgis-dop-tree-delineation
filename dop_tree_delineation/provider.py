"""Processing provider that groups the plugin's algorithms."""

from qgis.core import QgsProcessingProvider

from .algorithms.delineate_algorithm import DelineateTreeCrownsAlgorithm


class DopTreeDelineationProvider(QgsProcessingProvider):
    """Provider exposing the DOP Tree Delineation algorithms in the Toolbox."""

    def loadAlgorithms(self):
        self.addAlgorithm(DelineateTreeCrownsAlgorithm())

    def id(self):
        return "doptreedelineation"

    def name(self):
        return "DOP Tree Delineation"

    def longName(self):
        return "DOP Tree Delineation (U-Net)"
