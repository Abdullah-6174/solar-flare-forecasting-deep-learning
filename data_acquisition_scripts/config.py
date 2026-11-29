"""Shared configuration for the solar flare data pipeline."""
from pathlib import Path

# EDIT 1: absolute path to your data folder (the one that directly
# contains raw, processed, backup).
DATA_ROOT = Path("solar_flare_data")

# EDIT 2: the email you will register with JSOC.
JSOC_EMAIL = "your_email@example.com"

RAW = DATA_ROOT / "raw"
SHARP_DIR, SMARP_DIR = RAW / "sharp", RAW / "smarp"
PIL_DIR, GOES_DIR = RAW / "pil", RAW / "goes"
BOUCHERON_DIR = RAW / "boucheron"          # SHARP Cycle 24 images (Dryad)
PROCESSED, BACKUP = DATA_ROOT / "processed", DATA_ROOT / "backup"

# JSOC series (verified).
SHARP_SERIES = "hmi.sharp_cea_720s"
SMARP_SERIES = "mdi.smarp_cea_96m"

# Common cadence in minutes for both cycles (SMARP is natively 96 min).
CADENCE_MIN = 96

# Cycle windows in TAI.
SHARP_START, SHARP_END = "2010.05.01_TAI", "2020.12.31_TAI"   # Cycle 24
SMARP_START, SMARP_END = "1996.05.01_TAI", "2010.10.31_TAI"   # Cycle 23

# Identifier keywords (SHARP confirmed; SMARP to confirm at run time).
SHARP_ID_KEYS = ["HARPNUM", "T_REC", "NOAA_ARS", "QUALITY"]
SMARP_ID_KEYS = ["TARPNUM", "T_REC", "NOAA_ARS", "QUALITY"]

# Scalar parameters common to both instruments (line-of-sight only, since
# MDI has no vector field). SHARP names confirmed against the live series.
SHARP_PARAMS = ["USFLUXL", "MEANGBL", "R_VALUE", "AREA_ACR"]
# SMARP names to CONFIRM at run time against the live series.
SMARP_PARAMS = ["USFLUXL", "MEANGBL", "R_VALUE", "AREA"]

# Flare labelling.
FLARE_THRESHOLD_CLASS = "M"
HORIZONS_H = [24, 48]


if __name__ == "__main__":
    print("DATA_ROOT exists:", DATA_ROOT.exists())
    for p in (RAW, SHARP_DIR, SMARP_DIR, PIL_DIR, GOES_DIR,
              BOUCHERON_DIR, PROCESSED, BACKUP):
        status = "OK" if p.exists() else "MISSING"
        print(f"  [{status}] {p}")