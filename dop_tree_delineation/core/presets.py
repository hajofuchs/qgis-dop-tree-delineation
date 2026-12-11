"""Shared scenario presets for the DOP Tree Delineation algorithm and GUI.

Kept free of any QGIS/torch imports so it can be reused by the Processing
algorithm, the interactive dock widget and the unit tests alike.

A preset pre-configures the key inference options for a given image type. Index 0
is always "Custom" (use the values the user set explicitly); the other presets
override the relevant :class:`core.inference.InferenceConfig` fields.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# Human-readable labels shown in the GUI (order defines the enum indices).
# NOTE: An "Aerial photo \u2013 RGB" preset used to sit at index 1 but was
# removed because no matching pretrained model is currently distributed.
PRESET_OPTIONS: List[str] = [
    "Custom (use values below)",
    "Aerial photo \u2013 RGB-NIR (\u2248 5\u201315 cm, 8-bit)",
]

# Field overrides applied to an InferenceConfig for each non-custom preset.
PRESET_CONFIGS: Dict[int, Dict[str, Any]] = {
    1: {  # Aerial photo, RGB-NIR (typical band order R=1, G=2, B=3, NIR=4)
        "input_bands": [1, 2, 3, 4],
        "use_ndvi": True,
        "rescale_ndvi": True,
        "red_band": 1,
        "nir_band": 4,
        "divide_by": 255.0,
        "min_dist": 7,
        "sigma": 2.0,
    },
}

# Default preset selected in the GUI (Aerial photo RGB-NIR).
DEFAULT_PRESET_INDEX = 1


def preset_overrides(index: int) -> Optional[Dict[str, Any]]:
    """Return the override dict for a preset index, or None for Custom/unknown."""
    return PRESET_CONFIGS.get(index)


def apply_preset(config, index: int) -> List[str]:
    """Apply preset ``index`` to ``config`` in place.

    :returns: a list of "key=value" strings describing what was overridden
        (empty for the Custom preset).
    """
    overrides = preset_overrides(index)
    if not overrides:
        return []
    applied = []
    for key, value in overrides.items():
        setattr(config, key, value)
        applied.append(f"{key}={value}")
    return applied
