"""Interactive dock widget for one-click tree crown delineation.

Provides a lightweight alternative to the Processing dialog: pick a raster layer, a
model and a scenario preset, then run the same :func:`core.inference.run_delineation`
pipeline in a background :class:`core.inference_task.DelineationTask`.

The widget is built programmatically (no .ui file) to keep the plugin self-contained.
"""

from __future__ import annotations

from qgis.core import QgsApplication, QgsMapLayerProxyModel
from qgis.gui import QgsMapLayerComboBox
from qgis.PyQt.QtCore import QSize, Qt
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core import dependencies, model_download
from ..core.inference import InferenceConfig
from ..core.presets import DEFAULT_PRESET_INDEX, PRESET_OPTIONS
from . import LOGO_PATH, PLUGIN_TITLE

LOGO_SIZE = 32


def _header(parent):
    """Logo, plugin name and a one-line description shown above the tabs."""
    header = QWidget(parent)
    row = QHBoxLayout(header)
    row.setContentsMargins(6, 4, 6, 0)
    logo = QLabel(header)
    logo.setPixmap(QIcon(LOGO_PATH).pixmap(QSize(LOGO_SIZE, LOGO_SIZE)))
    logo.setFixedSize(LOGO_SIZE, LOGO_SIZE)
    text = QLabel(
        f"<b style='font-size:6.5pt'>{PLUGIN_TITLE}</b><br>"
        "<span style='font-size:6.5pt; color:gray'>Individual tree crowns from digital orthophotos (U-Net)</span>",
        header,
    )
    text.setWordWrap(True)
    row.addWidget(logo, 0, Qt.AlignTop)
    row.addWidget(text, 1)
    return header


class DelineationDockWidget(QDockWidget):
    """Dock with raster/model/preset selectors and a run button."""

    def __init__(self, iface, parent=None):
        super().__init__(PLUGIN_TITLE, parent)
        self.iface = iface
        self.setObjectName("DopTreeDelineationDock")
        self.setWindowIcon(QIcon(LOGO_PATH))
        self._task = None
        self._models_populated = False

        container = QWidget(self)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_header(container))
        self.tabs = QTabWidget(container)
        outer.addWidget(self.tabs)

        # --- "Run" tab: raster, models, preset, run/cancel, progress, status ---
        run_tab = QWidget()
        form = QFormLayout(run_tab)

        # Input raster layer selector (raster layers only).
        self.layer_combo = QgsMapLayerComboBox(container)
        self.layer_combo.setFilters(QgsMapLayerProxyModel.RasterLayer)
        form.addRow("Input raster:", self.layer_combo)

        # Model selector: a checkable list so several models can be ensembled.
        # Buttons to refresh the downloaded-model list and to browse for custom files.
        model_row = QHBoxLayout()
        self.model_list = QListWidget(container)
        self.model_list.setSelectionMode(QListWidget.NoSelection)
        self.model_list.setMaximumHeight(120)
        self.model_list.setToolTip(
            "Tick one or more models. Multiple ticked models are averaged (ensemble)."
        )
        button_col = QVBoxLayout()
        self.refresh_button = QToolButton(container)
        self.refresh_button.setText("\u21bb")
        self.refresh_button.setToolTip("Refresh the list of downloaded models")
        self.refresh_button.clicked.connect(self.refresh_models)
        self.browse_button = QToolButton(container)
        self.browse_button.setText("\u2026")
        self.browse_button.setToolTip("Browse for a custom model file (.pt/.pth)")
        self.browse_button.clicked.connect(self.browse_model)
        button_col.addWidget(self.refresh_button)
        button_col.addWidget(self.browse_button)
        button_col.addStretch(1)
        model_row.addWidget(self.model_list)
        model_row.addLayout(button_col)
        model_widget = QWidget(container)
        model_widget.setLayout(model_row)
        form.addRow("Models:", model_widget)

        # Scenario preset selector (shared with the Processing algorithm).
        self.preset_combo = QComboBox(container)
        self.preset_combo.addItems(PRESET_OPTIONS)
        self.preset_combo.setCurrentIndex(DEFAULT_PRESET_INDEX)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("Scenario preset:", self.preset_combo)

        # Run / Cancel buttons + progress bar + status label.
        button_row = QHBoxLayout()
        self.run_button = QPushButton("Run delineation", container)
        self.run_button.clicked.connect(self.run)
        self.cancel_button = QPushButton("Cancel", container)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        button_row.addWidget(self.run_button)
        button_row.addWidget(self.cancel_button)
        button_widget = QWidget(container)
        button_widget.setLayout(button_row)
        form.addRow(button_widget)

        self.progress = QProgressBar(container)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        form.addRow(self.progress)

        # Status / error output. A read-only text box (rather than a growing label)
        # keeps the panel a fixed height and lets the user select and copy long
        # error messages / tracebacks.
        self.status = QTextEdit(container)
        self.status.setReadOnly(True)
        self.status.setLineWrapMode(QTextEdit.WidgetWidth)
        self.status.setMaximumHeight(140)
        self.status.setPlaceholderText("Status and messages appear here.")
        form.addRow(self.status)
        self.tabs.addTab(run_tab, "Run")

        # --- "Parameters" tab: the editable inference options. Fields controlled by
        # a scenario preset are disabled unless the "Custom" preset is selected. ---
        params_tab = QWidget()
        params_form = QFormLayout(params_tab)
        self._build_parameter_widgets(params_tab, params_form)
        self.tabs.addTab(params_tab, "Parameters")

        self.setWidget(container)
        self.refresh_models()

    def _build_parameter_widgets(self, parent, form):
        """Create the editable inference-parameter widgets on the given form."""
        defaults = InferenceConfig(raster_path="", model_paths=[])

        self.red_band_spin = QSpinBox(parent)
        self.red_band_spin.setRange(1, 999)
        self.red_band_spin.setValue(defaults.red_band)
        form.addRow("Red band:", self.red_band_spin)

        self.nir_band_spin = QSpinBox(parent)
        self.nir_band_spin.setRange(1, 999)
        self.nir_band_spin.setValue(defaults.nir_band)
        form.addRow("NIR band:", self.nir_band_spin)

        self.use_ndvi_check = QCheckBox(parent)
        self.use_ndvi_check.setChecked(defaults.use_ndvi)
        form.addRow("Append NDVI:", self.use_ndvi_check)

        self.rescale_ndvi_check = QCheckBox(parent)
        self.rescale_ndvi_check.setChecked(defaults.rescale_ndvi)
        form.addRow("Rescale NDVI:", self.rescale_ndvi_check)

        self.divide_by_spin = QDoubleSpinBox(parent)
        self.divide_by_spin.setRange(1.0, 65535.0)
        self.divide_by_spin.setDecimals(1)
        self.divide_by_spin.setValue(defaults.divide_by)
        form.addRow("Divide input by:", self.divide_by_spin)

        self.min_dist_spin = QSpinBox(parent)
        self.min_dist_spin.setRange(1, 999)
        self.min_dist_spin.setValue(defaults.min_dist)
        form.addRow("Min distance:", self.min_dist_spin)

        self.sigma_spin = QDoubleSpinBox(parent)
        self.sigma_spin.setRange(0.0, 50.0)
        self.sigma_spin.setSingleStep(0.5)
        self.sigma_spin.setValue(defaults.sigma)
        form.addRow("Gaussian sigma:", self.sigma_spin)

        self.label_threshold_spin = QDoubleSpinBox(parent)
        self.label_threshold_spin.setRange(0.0, 1.0)
        self.label_threshold_spin.setSingleStep(0.05)
        self.label_threshold_spin.setValue(defaults.label_threshold)
        form.addRow("Label threshold:", self.label_threshold_spin)

        self.binary_threshold_spin = QDoubleSpinBox(parent)
        self.binary_threshold_spin.setRange(0.0, 1.0)
        self.binary_threshold_spin.setSingleStep(0.05)
        self.binary_threshold_spin.setValue(defaults.binary_threshold)
        form.addRow("Binary threshold:", self.binary_threshold_spin)

        self.tile_size_spin = QSpinBox(parent)
        self.tile_size_spin.setRange(64, 8192)
        self.tile_size_spin.setSingleStep(64)
        self.tile_size_spin.setValue(defaults.tile_size)
        form.addRow("Tile size:", self.tile_size_spin)

        self.overlap_spin = QSpinBox(parent)
        self.overlap_spin.setRange(0, 2048)
        self.overlap_spin.setSingleStep(16)
        self.overlap_spin.setValue(defaults.overlap)
        form.addRow("Overlap:", self.overlap_spin)

        self.device_combo = QComboBox(parent)
        self.device_combo.addItems(["auto", "cpu", "cuda"])
        form.addRow("Compute device:", self.device_combo)

        # Widgets that a non-Custom scenario preset overrides at run time.
        self._preset_controlled_widgets = [
            self.red_band_spin,
            self.nir_band_spin,
            self.use_ndvi_check,
            self.rescale_ndvi_check,
            self.divide_by_spin,
            self.min_dist_spin,
            self.sigma_spin,
        ]

        self._update_param_enabled_state()

    def _on_preset_changed(self, _index=None):
        """Enable preset-controlled fields only for the Custom preset."""
        self._update_param_enabled_state()

    def _update_param_enabled_state(self):
        """Grey out preset-controlled widgets while a non-Custom preset is active."""
        # Index 0 is always "Custom"; any other index applies a preset override.
        is_custom = self.preset_combo.currentIndex() == 0
        for widget in self._preset_controlled_widgets:
            widget.setEnabled(is_custom)

    def refresh_models(self):
        """Reload the checkable model list from the downloaded-models directory.

        Existing tick marks and any custom (browsed) entries are preserved. On the
        very first population every downloaded model is ticked so ensembling works
        out of the box.
        """
        previously_checked = set(self._checked_model_paths())
        # Preserve custom (browsed) entries the user added: (label, path, checked).
        custom = []
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            path = item.data(Qt.UserRole)
            if path and item.text().startswith("[custom] "):
                custom.append((item.text(), path))

        self.model_list.clear()
        models = model_download.available_models()
        first_time = not self._models_populated

        for path in models:
            checked = first_time or str(path) in previously_checked
            self._add_model_item(path.name, str(path), checked)
        for text, path in custom:
            self._add_model_item(text, path, path in previously_checked or first_time)

        self._models_populated = True

    def _add_model_item(self, label, path, checked):
        """Append a checkable model entry to the list."""
        item = QListWidgetItem(label, self.model_list)
        item.setData(Qt.UserRole, path)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if checked else Qt.Unchecked)

    def _checked_model_paths(self):
        """Return the file paths of all ticked models, in list order."""
        paths = []
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            if item.checkState() == Qt.Checked:
                path = item.data(Qt.UserRole)
                if path:
                    paths.append(path)
        return paths

    def browse_model(self):
        """Let the user pick a custom TorchScript model file (.pt/.pth)."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select a model file",
            "",
            "PyTorch models (*.pt *.pth);;All files (*.*)",
        )
        if not path:
            return
        import os

        # If the file is already listed, just tick it instead of duplicating.
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            if item.data(Qt.UserRole) == path:
                item.setCheckState(Qt.Checked)
                return
        self._add_model_item("[custom] " + os.path.basename(path), path, True)

    def cancel(self):
        """Request cancellation of the running task."""
        if self._task is not None:
            self.status.setText("Canceling\u2026")
            self.cancel_button.setEnabled(False)
            self._task.cancel()

    def _set_running(self, running: bool):
        self.run_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.preset_combo.setEnabled(not running)
        self.model_list.setEnabled(not running)
        self.refresh_button.setEnabled(not running)
        self.browse_button.setEnabled(not running)
        self.layer_combo.setEnabled(not running)
        # Always-editable parameters follow the running state directly.
        for widget in (
            self.label_threshold_spin,
            self.binary_threshold_spin,
            self.tile_size_spin,
            self.overlap_spin,
            self.device_combo,
        ):
            widget.setEnabled(not running)
        # Preset-controlled parameters additionally depend on the active preset.
        if running:
            for widget in self._preset_controlled_widgets:
                widget.setEnabled(False)
        else:
            self._update_param_enabled_state()

    def run(self):
        """Validate inputs and launch the background delineation task."""
        # Ensure dependencies (torch etc.) are importable before starting.
        missing = dependencies.missing_packages()
        if missing:
            self.status.setText(
                "Missing packages: "
                + ", ".join(r.pip_name for r in missing)
                + ". Use 'Check / install dependencies…' first."
            )
            return

        layer = self.layer_combo.currentLayer()
        if layer is None:
            self.status.setText("Please select an input raster layer.")
            return

        model_paths = self._checked_model_paths()
        if not model_paths:
            self.status.setText(
                "No model selected. Tick one or more models, or use 'Download "
                "pretrained models…' / the browse (…) button to add a model file."
            )
            return

        # Build the config lazily (imports inference, which lazily imports torch).
        from ..core.inference import InferenceConfig
        from ..core.inference_task import DelineationTask
        from ..core.presets import apply_preset

        config = InferenceConfig(
            raster_path=layer.source(),
            model_paths=model_paths,
            red_band=self.red_band_spin.value(),
            nir_band=self.nir_band_spin.value(),
            use_ndvi=self.use_ndvi_check.isChecked(),
            rescale_ndvi=self.rescale_ndvi_check.isChecked(),
            divide_by=self.divide_by_spin.value(),
            min_dist=self.min_dist_spin.value(),
            sigma=self.sigma_spin.value(),
            label_threshold=self.label_threshold_spin.value(),
            binary_threshold=self.binary_threshold_spin.value(),
            tile_size=self.tile_size_spin.value(),
            overlap=self.overlap_spin.value(),
            device=self.device_combo.currentText(),
        )
        # A non-Custom preset overrides the preset-controlled fields above.
        applied = apply_preset(config, self.preset_combo.currentIndex())
        preset_name = self.preset_combo.currentText()

        self._set_running(True)
        self.progress.setValue(0)
        self.status.setText(f"Running preset '{preset_name}'…")

        task = DelineationTask(config, layer_name=f"Tree Crowns ({layer.name()})")
        task.progressChanged.connect(lambda p: self.progress.setValue(int(p)))
        task.taskCompleted.connect(lambda: self._on_finished(True, task))
        task.taskTerminated.connect(lambda: self._on_finished(False, task))
        self._task = task
        QgsApplication.taskManager().addTask(task)

    def _on_finished(self, ok: bool, task):
        self._set_running(False)
        self.progress.setValue(100 if ok else 0)
        if ok:
            self.status.setText("Done. Crown polygons added to the project.")
            self._task = None
            return

        exc = task.exception() if hasattr(task, "exception") else None
        tb = task.traceback() if hasattr(task, "traceback") else ""
        summary = f"Failed: {exc or 'canceled or error'}"
        # Show the full traceback (if any) in the read-only, selectable status box
        # so it can be copied; fall back to the short summary otherwise. Use
        # setPlainText so angle brackets (e.g. "<module>") are not eaten as HTML.
        self.status.setPlainText(tb.strip() if tb else summary)
        # Also record it in the QGIS log for good measure.
        from qgis.core import Qgis, QgsMessageLog

        QgsMessageLog.logMessage(
            (tb.strip() or summary), "DOP Tree Delineation", Qgis.Critical
        )
        self._task = None
