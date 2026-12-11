"""A QgsTask that runs delineation off the GUI thread.

This is used for the interactive (non-Processing) path, e.g. a toolbar button or
dock widget. It runs the same :func:`core.inference.run_delineation` pipeline but
collects features into an in-memory layer that is added to the project on the main
thread in :meth:`finished`.
"""

from __future__ import annotations

from qgis.core import (
    QgsFeatureSink,
    QgsProject,
    QgsTask,
    QgsVectorLayer,
)


class DelineationTask(QgsTask):
    """Background task wrapping the tree crown delineation pipeline."""

    def __init__(self, config, layer_name="Tree Crowns"):
        super().__init__("DOP tree delineation", QgsTask.CanCancel)
        self.config = config
        self.layer_name = layer_name
        self._result_layer = None
        self._exception = None
        self._traceback = ""

    def run(self):
        """Executed on a background thread. Must not touch the GUI."""
        try:
            from .inference import output_fields, run_delineation

            crs = self._raster_crs(self.config.raster_path)
            uri = f"Polygon?crs={crs}" if crs else "Polygon"
            layer = QgsVectorLayer(uri, self.layer_name, "memory")
            layer.dataProvider().addAttributes(output_fields())
            layer.updateFields()

            sink = layer.dataProvider()
            run_delineation(self.config, _ProviderSink(sink), self)
            if self.isCanceled():
                return False

            self._result_layer = layer
            return True
        except Exception as exc:  # noqa: BLE001 - report any failure to finished()
            import traceback

            self._exception = exc
            self._traceback = traceback.format_exc()
            return False

    def finished(self, result):
        """Executed on the main thread once run() returns."""
        if result and self._result_layer is not None:
            QgsProject.instance().addMapLayer(self._result_layer)

    def pushInfo(self, message):  # noqa: N802 - QgsFeedback-compatible API
        """Log a progress message (the inference pipeline calls this via feedback)."""
        from qgis.core import Qgis, QgsMessageLog

        QgsMessageLog.logMessage(str(message), "DOP Tree Delineation", Qgis.Info)

    def exception(self):
        return self._exception

    def traceback(self):
        """Return the formatted traceback string of a failed run (or "")."""
        return self._traceback

    @staticmethod
    def _raster_crs(path):
        from qgis.core import QgsRasterLayer

        rl = QgsRasterLayer(path, "tmp")
        return rl.crs().authid() if rl.isValid() else ""


class _ProviderSink(QgsFeatureSink):
    """Adapt a QgsVectorDataProvider to the QgsFeatureSink API used by the pipeline."""

    def __init__(self, provider):
        super().__init__()
        self._provider = provider

    def addFeature(self, feature, flags=QgsFeatureSink.Flags()):  # noqa: N802
        return self._provider.addFeature(feature)

    def addFeatures(self, features, flags=QgsFeatureSink.Flags()):  # noqa: N802
        return self._provider.addFeatures(features)
