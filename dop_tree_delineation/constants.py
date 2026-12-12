"""Name and logo shared by the plugin menu, toolbar and Processing provider/algorithm."""

import os

PLUGIN_TITLE = "DOP Tree Delineation"
ALGORITHM_TITLE = "DOP tree delineation"
PROVIDER_ID = "doptreedelineation"
ALGORITHM_ID = f"{PROVIDER_ID}:delineatetreecrowns"
LOGO_PATH = os.path.join(os.path.dirname(__file__), "DOP_Tree_Delineation_Logo.svg")
