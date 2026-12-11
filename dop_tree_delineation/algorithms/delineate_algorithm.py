"""The "Delineate Tree Crowns" Processing algorithm.

Wraps tiled U-Net inference (TreeCrownDelineation) as a QgsProcessingAlgorithm so it
is available in the Processing Toolbox, the Graphical Modeler and batch mode.

The heavy lifting (PyTorch inference + polygon extraction) lives in
``core.inference`` so it can also be driven from a QgsTask in the GUI.
"""

from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterBand,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFile,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterLayer,
)
from qgis.core import QgsWkbTypes

from ..core.presets import DEFAULT_PRESET_INDEX, PRESET_CONFIGS, PRESET_OPTIONS
from ..gui import PLUGIN_TITLE


class DelineateTreeCrownsAlgorithm(QgsProcessingAlgorithm):
    """Run U-Net inference on a raster and output individual tree crown polygons."""

    INPUT = "INPUT"
    MODELS = "MODELS"
    RED_BAND = "RED_BAND"
    NIR_BAND = "NIR_BAND"
    USE_NDVI = "USE_NDVI"
    RESCALE_NDVI = "RESCALE_NDVI"
    DIVIDE_BY = "DIVIDE_BY"
    MIN_DIST = "MIN_DIST"
    SIGMA = "SIGMA"
    LABEL_THRESHOLD = "LABEL_THRESHOLD"
    BINARY_THRESHOLD = "BINARY_THRESHOLD"
    TILE_SIZE = "TILE_SIZE"
    OVERLAP = "OVERLAP"
    DEVICE = "DEVICE"
    PRESET = "PRESET"
    OUTPUT = "OUTPUT"

    DEVICE_OPTIONS = ["auto", "cpu", "cuda"]

    # Scenario presets live in the shared, QGIS-free core.presets module so the
    # interactive dock widget and the unit tests can reuse them.
    PRESET_OPTIONS = PRESET_OPTIONS
    PRESET_CONFIGS = PRESET_CONFIGS

    def createInstance(self):
        return DelineateTreeCrownsAlgorithm()

    @staticmethod
    def _default_model_path():
        """Pre-fill the model parameter with every downloaded model (ensemble).

        All available TorchScript models are joined with ``;`` so the algorithm
        ensembles the full downloaded model set by default. The user can still
        trim this to a single file in the parameter widget.
        """
        try:
            from ..core.model_download import available_models

            models = available_models()
            return ";".join(str(m) for m in models) if models else None
        except Exception:
            return None

    def name(self):
        return "delineatetreecrowns"

    def displayName(self):
        return "Delineate tree crowns"

    def group(self):
        return "Segmentation"

    def groupId(self):
        return "segmentation"

    def shortHelpString(self):
        custom, aerial = PRESET_OPTIONS[0], PRESET_OPTIONS[1]
        menu = f"Plugins \u2192 {PLUGIN_TITLE} \u2192"
        return (
            "Delineates individual tree crowns in a digital orthophoto (DOP) or another "
            "RGB / RGB-NIR raster with the U-Net model of TreeCrownDelineation "
            "(Freudenberg et al., 2022) and writes them as polygons ('Tree crowns').\n\n"
            "MODEL FILE(S): one or more TorchScript models (.pt, loadable with "
            "torch.jit.load), pre-filled with all downloaded models. Several models are "
            "averaged (ensemble). Inference runs in tiles ('Tile size (pixels)', "
            "'Tile overlap (pixels)') to bound memory usage.\n\n"
            f"SCENARIO PRESET: configures the key options for an image type. Any preset "
            f"other than '{custom}' overrides 'Red band', 'NIR band (for NDVI)', "
            "'Append NDVI to input bands', 'Rescale NDVI to 0..1', "
            "'Divide input by (e.g. 255 for 8-bit)', "
            "'Minimum distance between trees (pixels)' and 'Gaussian blur sigma (pixels)'.\n\n"
            "EXAMPLE \u2013 aerial orthophotos (DOP):\n"
            f"  1. {menu} Download pretrained models\u2026\n"
            "  2. Load the 8-bit DOP with 4 bands (RGB-NIR).\n"
            f"  3. Scenario preset: '{aerial}'.\n"
            "  4. Keep the pre-filled model file(s) and run.\n\n"
            "Requires PyTorch, torchvision, scipy and scikit-image in the QGIS Python "
            f"environment: {menu} Check / install dependencies\u2026\n\n"
            f"The same workflow is available interactively in {menu} "
            "DOP tree delineation panel\u2026"
        )

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT, "Input raster (RGB or RGB-NIR)"
            )
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.MODELS,
                "Model file(s) (TorchScript .pt; multiple = ensemble)",
                behavior=QgsProcessingParameterFile.File,
                fileFilter="PyTorch models (*.pt *.pth);;All files (*.*)",
                defaultValue=self._default_model_path(),
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.PRESET,
                "Scenario preset (overrides the options below unless 'Custom')",
                options=self.PRESET_OPTIONS,
                defaultValue=DEFAULT_PRESET_INDEX,
            )
        )
        self.addParameter(
            QgsProcessingParameterBand(
                self.RED_BAND, "Red band", parentLayerParameterName=self.INPUT,
                defaultValue=1,
            )
        )
        nir = QgsProcessingParameterBand(
            self.NIR_BAND, "NIR band (for NDVI)", parentLayerParameterName=self.INPUT,
            defaultValue=4, optional=True,
        )
        self.addParameter(nir)
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.USE_NDVI, "Append NDVI to input bands", defaultValue=True
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.RESCALE_NDVI, "Rescale NDVI to 0..1", defaultValue=True
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.DIVIDE_BY, "Divide input by (e.g. 255 for 8-bit)",
                type=QgsProcessingParameterNumber.Double, defaultValue=255.0, minValue=1e-6,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_DIST, "Minimum distance between trees (pixels)",
                type=QgsProcessingParameterNumber.Integer, defaultValue=5, minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.SIGMA, "Gaussian blur sigma (pixels)",
                type=QgsProcessingParameterNumber.Double, defaultValue=2.0, minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.LABEL_THRESHOLD, "Label threshold",
                type=QgsProcessingParameterNumber.Double, defaultValue=0.5,
                minValue=0.0, maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BINARY_THRESHOLD, "Binary masking threshold",
                type=QgsProcessingParameterNumber.Double, defaultValue=0.1,
                minValue=0.0, maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.TILE_SIZE, "Tile size (pixels)",
                type=QgsProcessingParameterNumber.Integer, defaultValue=1024, minValue=64,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.OVERLAP, "Tile overlap (pixels)",
                type=QgsProcessingParameterNumber.Integer, defaultValue=64, minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.DEVICE, "Compute device", options=self.DEVICE_OPTIONS, defaultValue=0
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT, "Tree crowns",
                type=QgsProcessing.TypeVectorPolygon,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        # Import lazily so the plugin still loads when torch is missing.
        try:
            from ..core import dependencies
            dependencies.ensure_on_path()
            from ..core.inference import InferenceConfig, output_fields, run_delineation
        except ImportError as exc:  # pragma: no cover - depends on user env
            raise QgsProcessingException(
                "Could not import the inference backend. Install the required "
                f"packages via the menu 'Plugins → {PLUGIN_TITLE} → "
                "Check / install dependencies…', which installs PyTorch (CPU or CUDA, "
                "detected automatically) into your QGIS user profile.\n\n"
                f"Original error: {exc}"
            )

        raster = self.parameterAsRasterLayer(parameters, self.INPUT, context)
        if raster is None:
            raise QgsProcessingException("Invalid input raster.")

        models_param = self.parameterAsFile(parameters, self.MODELS, context)
        model_paths = [p for p in str(models_param).split(";") if p.strip()]
        if not model_paths:
            raise QgsProcessingException("At least one model file is required.")

        config = InferenceConfig(
            raster_path=raster.source(),
            model_paths=model_paths,
            red_band=self.parameterAsInt(parameters, self.RED_BAND, context),
            nir_band=self.parameterAsInt(parameters, self.NIR_BAND, context),
            use_ndvi=self.parameterAsBool(parameters, self.USE_NDVI, context),
            rescale_ndvi=self.parameterAsBool(parameters, self.RESCALE_NDVI, context),
            divide_by=self.parameterAsDouble(parameters, self.DIVIDE_BY, context),
            min_dist=self.parameterAsInt(parameters, self.MIN_DIST, context),
            sigma=self.parameterAsDouble(parameters, self.SIGMA, context),
            label_threshold=self.parameterAsDouble(parameters, self.LABEL_THRESHOLD, context),
            binary_threshold=self.parameterAsDouble(parameters, self.BINARY_THRESHOLD, context),
            tile_size=self.parameterAsInt(parameters, self.TILE_SIZE, context),
            overlap=self.parameterAsInt(parameters, self.OVERLAP, context),
            device=self.DEVICE_OPTIONS[self.parameterAsEnum(parameters, self.DEVICE, context)],
        )

        # Apply a scenario preset (unless "Custom"), overriding the relevant options.
        from ..core.presets import apply_preset

        preset_index = self.parameterAsEnum(parameters, self.PRESET, context)
        applied = apply_preset(config, preset_index)
        if applied:
            feedback.pushInfo(
                f"Applied preset '{self.PRESET_OPTIONS[preset_index]}': "
                + ", ".join(applied)
            )

        sink, dest_id = self.parameterAsSink(
            parameters, self.OUTPUT, context,
            output_fields(),
            QgsWkbTypes.Polygon,
            raster.crs(),
        )
        if sink is None:
            raise QgsProcessingException("Could not create output sink.")

        run_delineation(config, sink, feedback)

        return {self.OUTPUT: dest_id}
