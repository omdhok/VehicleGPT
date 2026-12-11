"""Central settings for VehicleGPT. Every other file imports from here."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "vehicle.db"
DATASET_CSV = DATA_DIR / "simulated_vehicle_data.csv"

DATA_SOURCE_LABEL = "SIMULATED DATA"   # shown on every reading

# Alert thresholds (used in the alert phase; configurable)
THRESHOLDS = {
    "engine_temp_warn_c": 85.0,
    "engine_temp_critical_c": 100.0,
    "fuel_low_pct": 15.0,
    "battery_low_v": 12.2,
    "battery_high_v": 14.8,
    "efficiency_low_kmpl": 8.0,
}

# Simulator settings
TANK_CAPACITY_L = 40.0
AMBIENT_TEMP_C = 32.0
