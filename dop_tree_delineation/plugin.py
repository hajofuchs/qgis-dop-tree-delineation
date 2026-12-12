"""Main plugin class: Processing provider, Plugins menu, toolbar button and installers."""

from qgis.core import Qgis, QgsApplication, QgsMessageLog
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction, QMessageBox, QPushButton

from .constants import ALGORITHM_ID, ALGORITHM_TITLE, LOGO_PATH, PLUGIN_TITLE, PROVIDER_ID
from .core import dependencies
from .core import model_download
from .provider import DopTreeDelineationProvider


class DopTreeDelineationPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.actions = []
        self.action_run = None
        # Running background tasks. QGIS only keeps the C++ side of a Python
        # QgsTask alive, so the Python object must stay referenced until it ends.
        self._install_task = None
        self._download_task = None
        # Message bar items that are replaced by the next step of the installation
        self._install_hint = None
        self._install_wait = None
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
        from :meth:`initGui`.
        """
        registry = QgsApplication.processingRegistry()
        existing = registry.providerById(PROVIDER_ID)
        if existing is not None:
            self.provider = existing
            return
        self.provider = DopTreeDelineationProvider()
        registry.addProvider(self.provider)

    def initGui(self):
        icon = QIcon(LOGO_PATH)
        parent = self.iface.mainWindow()
        self.action_run = QAction(icon, f"{ALGORITHM_TITLE}…", parent)
        self.action_run.triggered.connect(self.open_algorithm)
        install = QAction("Check / install dependencies…", parent)
        install.triggered.connect(self.install_dependencies)
        download = QAction("Download pretrained models…", parent)
        download.triggered.connect(self.download_models)
        self.actions = [self.action_run, install, download]
        for action in self.actions:
            self.iface.addPluginToMenu(PLUGIN_TITLE, action)
        self.iface.addToolBarIcon(self.action_run)
        self._set_plugin_submenu_icon(icon)

        try:
            self.initProcessing()
        except Exception as exc:  # noqa: BLE001 - never let this hide the menu
            QgsMessageLog.logMessage(
                f"Processing provider registration failed: {exc}", PLUGIN_TITLE, Qgis.Warning
            )

        try:
            if dependencies.missing_packages():
                self._show_install_hint()
        except Exception as exc:  # noqa: BLE001 - never let this hide the menu
            QgsMessageLog.logMessage(f"Dependency check failed: {exc}", PLUGIN_TITLE, Qgis.Warning)

    def unload(self):
        if self.provider is not None:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None
        for action in self.actions:
            self.iface.removePluginMenu(PLUGIN_TITLE, action)
        if self.action_run is not None:
            self.iface.removeToolBarIcon(self.action_run)
        self.actions = []
        self.action_run = None
        self._pop_message("_install_hint")
        self._pop_message("_install_wait")

    def _set_plugin_submenu_icon(self, icon):
        """Show the logo next to the plugin's submenu in the Plugins menu.

        addPluginToMenu() creates the submenu but offers no way to set its icon,
        so the submenu action is looked up by its title.
        """
        for action in self.iface.pluginMenu().actions():
            if action.menu() is not None and action.text().replace("&", "") == PLUGIN_TITLE:
                action.setIcon(icon)
                break

    def open_algorithm(self):
        import processing

        processing.execAlgorithmDialog(ALGORITHM_ID, {})

    # --- message bar -------------------------------------------------------
    def _pop_message(self, attribute):
        widget = getattr(self, attribute)
        setattr(self, attribute, None)
        if widget is None:
            return
        try:
            self.iface.messageBar().popWidget(widget)
        except RuntimeError:  # already closed by the user
            pass

    def _show_install_hint(self):
        bar = self.iface.messageBar()
        widget = bar.createMessage(
            PLUGIN_TITLE, "PyTorch and the other required packages are not installed yet."
        )
        button = QPushButton("Install dependencies…", widget)
        button.clicked.connect(self.install_dependencies)
        widget.layout().addWidget(button)
        bar.pushWidget(widget, Qgis.Info)
        self._install_hint = widget

    def _show_install_wait(self, names):
        bar = self.iface.messageBar()
        widget = bar.createMessage(
            PLUGIN_TITLE,
            f"Installing {names} … please wait (several minutes).",
        )
        bar.pushWidget(widget, Qgis.Info)
        self._install_wait = widget

    # --- installers ---------------------------------------------------------
    def install_dependencies(self):
        """Check/update dependencies (auto-detects CPU vs CUDA)."""
        if self._install_task is not None:
            self.iface.messageBar().pushInfo(PLUGIN_TITLE, "The dependency installation is still running.")
            return
        missing = dependencies.missing_packages()
        if not missing:
            self._pop_message("_install_hint")
            QMessageBox.information(
                self.iface.mainWindow(), PLUGIN_TITLE, "All dependencies are already installed."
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
            self._pop_message("_install_wait")
            if success:
                self.iface.messageBar().pushMessage(
                    PLUGIN_TITLE,
                    f"Dependencies installed. You can now run {ALGORITHM_TITLE}.",
                    Qgis.Success,
                    10,
                )
            else:
                self.iface.messageBar().pushMessage(
                    PLUGIN_TITLE,
                    "Dependency installation failed — see View → Panels → Log Messages "
                    f"→ {PLUGIN_TITLE}.",
                    Qgis.Critical,
                    0,
                )
                self._show_install_hint()

        self._pop_message("_install_hint")
        self._show_install_wait(names)
        self._install_task = dependencies.make_install_task(on_log=self._log, on_done=on_done)
        QgsApplication.taskManager().addTask(self._install_task)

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

        reply = QMessageBox.question(self.iface.mainWindow(), "Download pretrained models", msg)
        if reply != QMessageBox.Yes:
            return

        def on_done(success, models, error):
            self._download_task = None
            if success:
                self.iface.messageBar().pushMessage(
                    PLUGIN_TITLE, f"Downloaded {len(models)} model file(s) to {dest}.", Qgis.Success, 10
                )
            else:
                self.iface.messageBar().pushMessage(
                    PLUGIN_TITLE, f"Model download failed: {error or 'unknown error'}.", Qgis.Critical, 0
                )

        self._download_task = model_download.make_download_task(on_log=self._log, on_done=on_done)
        QgsApplication.taskManager().addTask(self._download_task)
        self.iface.messageBar().pushInfo(PLUGIN_TITLE, "Downloading the pretrained models in the background…")
