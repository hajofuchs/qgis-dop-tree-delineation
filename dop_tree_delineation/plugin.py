"""Main plugin class: registers the Processing provider with QGIS."""

from qgis.core import Qgis, QgsApplication, QgsMessageLog
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction, QMessageBox, QPushButton

from .core import dependencies
from .core import model_download
from .gui import LOGO_PATH, PLUGIN_TITLE
from .provider import DopTreeDelineationProvider


class DopTreeDelineationPlugin:
    """Minimal plugin whose sole job is to (un)register the Processing provider."""

    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.action_install = None
        self.action_download = None
        self.action_panel = None
        self.dock = None
        # Running background tasks. QGIS only keeps the C++ side of a Python
        # QgsTask alive, so the Python object must stay referenced until it ends.
        self._install_task = None
        self._download_task = None
        # Make previously installed dependencies importable before anything else.
        dependencies.ensure_on_path()

    @staticmethod
    def _log(message):
        """pip / download output goes to View → Panels → Log Messages (thread-safe)."""
        QgsMessageLog.logMessage(str(message), PLUGIN_TITLE, Qgis.Info)

    def initProcessing(self):
        """Create and register the Processing provider (idempotent).

        QGIS may call this automatically for plugins declaring
        ``hasProcessingProvider=yes`` in metadata.txt, in addition to the call
        from :meth:`initGui`. Guard against registering the provider twice so a
        restart never fails on a duplicate-provider error.
        """
        registry = QgsApplication.processingRegistry()
        existing = registry.providerById("doptreedelineation")
        if existing is not None:
            self.provider = existing
            return
        self.provider = DopTreeDelineationProvider()
        registry.addProvider(self.provider)

    def initGui(self):
        """Called by QGIS when the plugin is loaded."""
        # Add the menu entries first so they always appear, even if provider
        # registration or the dependency check below runs into trouble.
        icon = QIcon(LOGO_PATH)
        self.action_panel = QAction(
            icon, "DOP tree delineation panel…", self.iface.mainWindow()
        )
        self.action_panel.triggered.connect(self.show_panel)
        self.iface.addPluginToMenu(PLUGIN_TITLE, self.action_panel)

        self.action_install = QAction(
            "Check / install dependencies…", self.iface.mainWindow()
        )
        self.action_install.triggered.connect(self.install_dependencies)
        self.iface.addPluginToMenu(PLUGIN_TITLE, self.action_install)

        self.action_download = QAction(
            "Download pretrained models…", self.iface.mainWindow()
        )
        self.action_download.triggered.connect(self.download_models)
        self.iface.addPluginToMenu(PLUGIN_TITLE, self.action_download)
        self._set_plugin_submenu_icon(icon)

        try:
            self.initProcessing()
        except Exception as exc:  # noqa: BLE001 - never let this hide the menu
            QgsMessageLog.logMessage(
                f"Processing provider registration failed: {exc}",
                "DOP Tree Delineation",
                Qgis.Warning,
            )

        try:
            self._maybe_prompt_for_dependencies()
        except Exception as exc:  # noqa: BLE001 - never let this hide the menu
            QgsMessageLog.logMessage(
                f"Dependency check failed: {exc}",
                "DOP Tree Delineation",
                Qgis.Warning,
            )

    def unload(self):
        """Called by QGIS when the plugin is unloaded."""
        if self.provider is not None:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None
        if self.dock is not None:
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()
            self.dock = None
        for action in (self.action_panel, self.action_install, self.action_download):
            if action is not None:
                self.iface.removePluginMenu(PLUGIN_TITLE, action)
        self.action_panel = None
        self.action_install = None
        self.action_download = None

    def _set_plugin_submenu_icon(self, icon):
        """Show the logo next to the plugin's submenu in the Plugins menu.

        addPluginToMenu() creates the submenu but offers no way to set its icon,
        so the submenu action is looked up by its title.
        """
        for action in self.iface.pluginMenu().actions():
            if action.menu() is not None and action.text().replace("&", "") == PLUGIN_TITLE:
                action.setIcon(icon)
                break

    def show_panel(self):
        """Create (once) and show the interactive delineation dock."""
        if self.dock is None:
            from .gui.delineation_dock import DelineationDockWidget

            self.dock = DelineationDockWidget(self.iface, self.iface.mainWindow())
            self.iface.addDockWidget(Qt.RightDockWidgetArea, self.dock)
        self.dock.refresh_models()
        self.dock.show()
        self.dock.raise_()



    def _maybe_prompt_for_dependencies(self):
        """Show a non-blocking message-bar prompt if dependencies are missing."""
        missing = dependencies.missing_packages()
        if not missing:
            return

        _, torch_label = dependencies.torch_index_url()
        button_flavor = "CUDA" if "cu" in torch_label.lower() or "CUDA" in torch_label else "CPU"
        widget = self.iface.messageBar().createMessage(
            "DOP Tree Delineation",
            "Required packages are missing: "
            + ", ".join(r.pip_name for r in missing),
        )
        button = QPushButton(widget)
        button.setText(f"Install now ({button_flavor})")
        button.pressed.connect(self.install_dependencies)
        widget.layout().addWidget(button)
        self.iface.messageBar().pushWidget(widget, Qgis.Warning)

    def install_dependencies(self):
        """Check/update dependencies (auto-detects CPU vs CUDA)."""
        if self._install_task is not None:
            self.iface.messageBar().pushInfo(
                PLUGIN_TITLE, "The dependency installation is still running."
            )
            return
        missing = dependencies.missing_packages()
        if not missing:
            QMessageBox.information(
                self.iface.mainWindow(),
                "DOP Tree Delineation",
                "All dependencies are already installed.",
            )
            return

        names = ", ".join(r.pip_name for r in missing)
        _, torch_label = dependencies.torch_index_url()
        reply = QMessageBox.question(
            self.iface.mainWindow(),
            "Install dependencies",
            "The following packages will be downloaded and installed "
            f"into your QGIS user profile:\n\n{names}\n\n"
            f"PyTorch flavor: {torch_label}\n"
            "(set the TCD_TORCH_INDEX environment variable to override, e.g. "
            "the CPU or a specific cuXYZ index).\n\n"
            "This may take several minutes. Continue?",
        )
        if reply != QMessageBox.Yes:
            return

        def on_done(success):
            self._install_task = None
            if success:
                self.iface.messageBar().pushSuccess(
                    "DOP Tree Delineation",
                    "Dependencies installed. You can now run the delineation algorithm.",
                )
            else:
                self.iface.messageBar().pushWarning(
                    "DOP Tree Delineation",
                    "Dependency installation failed — see View → Panels → Log Messages "
                    f"({PLUGIN_TITLE}).",
                )

        self._install_task = dependencies.make_install_task(on_log=self._log, on_done=on_done)
        QgsApplication.taskManager().addTask(self._install_task)
        self.iface.messageBar().pushInfo(
            PLUGIN_TITLE,
            "Installing dependencies in the background. This may take several minutes; "
            f"progress: View → Panels → Log Messages ({PLUGIN_TITLE}).",
        )

    def download_models(self):
        """Download the pretrained TreeCrownDelineation weights in the background."""
        if self._download_task is not None:
            self.iface.messageBar().pushInfo(PLUGIN_TITLE, "The model download is still running.")
            return
        existing = model_download.available_models()
        dest = model_download.models_dir()
        msg = f"Pretrained models will be downloaded to:\n{dest}\n\n"
        if existing:
            msg += f"{len(existing)} model file(s) are already present. "
        msg += "The download may be several hundred MB. Continue?"

        reply = QMessageBox.question(
            self.iface.mainWindow(), "Download pretrained models", msg
        )
        if reply != QMessageBox.Yes:
            return

        def on_done(success, models, error):
            self._download_task = None
            if success:
                self.iface.messageBar().pushSuccess(
                    "DOP Tree Delineation",
                    f"Downloaded {len(models)} model file(s) to {dest}.",
                )
            else:
                self.iface.messageBar().pushWarning(
                    "DOP Tree Delineation",
                    f"Model download failed: {error or 'unknown error'}.",
                )

        self._download_task = model_download.make_download_task(on_log=self._log, on_done=on_done)
        QgsApplication.taskManager().addTask(self._download_task)



