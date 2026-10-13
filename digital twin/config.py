"""All settings and assumptions for the Digital Twin (n's part) live here.

Edit the numbers below to match your college. Nothing in this file is measured
data: appliance wattages and the CO2 factor are assumptions used for ESTIMATES.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"      # s drops CV JSON files here (folder mode)
OUTPUT_DIR = BASE_DIR / "output"    # twin JSON files for a (GenAI) are written here
DATA_DIR = BASE_DIR / "data"        # saved room settings (room type, area)

SETTINGS_FILE = DATA_DIR / "room_settings.json"
HISTORY_FILE = OUTPUT_DIR / "history.json"

# Rated power in watts per appliance category. Replace with your real ratings.
APPLIANCE_WATTS = {
    "light": 20,        # one LED tube / ceiling light
    "fan": 75,          # ceiling fan
    "ac": 1500,         # 1.5 ton split AC (approx)
    "projector": 250,
    "screen": 100,      # TV, monitor, smart board
    "computer": 120,    # desktop or laptop with charger
}

# Which words in the CV "type" label map to which category.
# Order matters: the first match wins ("projector screen" -> projector).
CATEGORY_PHRASES = {
    "person": ["person", "people", "human", "student", "teacher"],
    "projector": ["projector"],
    "ac": ["ac", "air conditioner", "air conditioning", "aircon"],
    "fan": ["fan"],
    "light": ["light", "lights", "lamp", "tubelight", "tube light", "bulb", "chandelier"],
    "computer": ["computer", "laptop", "pc", "desktop"],
    "screen": ["tv", "television", "monitor", "screen", "smartboard", "smart board", "display"],
}

ON_VALUES = {"on", "true", "1", "yes", "lit", "running"}
OFF_VALUES = {"off", "false", "0", "no"}

# Approximate average CO2 emitted per kWh of Indian grid electricity (kg/kWh).
CO2_KG_PER_KWH = 0.71

DEFAULT_TARIFF_INR_PER_KWH = 8.0   # change to your college's actual tariff
DEFAULT_MIN_CONFIDENCE = 0.4

LOW_UTILISATION_PCT = 20.0         # below this share of seats used -> alert
CROWDED_M2_PER_PERSON = 1.0        # less floor area than this per person -> alert
NO_UTILISATION_ALERT_TYPES = {"corridor", "washroom"}

ROOM_TYPES = [
    "unspecified", "classroom", "lab", "seminar hall", "office",
    "staff room", "library", "corridor", "washroom", "other",
]

# Fans and lights are small and often detected with low confidence, so they are kept
# down to this confidence even when the sidebar slider is higher.
CATEGORY_MIN_CONF = {"fan": 0.2, "light": 0.2}
