"""Repair the Boucheron sequence manifest: its 'frames' relpaths use the
+10000 NOAA folder (e.g. 11093/...) but the real image folder is the original
four-digit number (1093/...). Rebuild each relpath so the folder matches the
filename's own leading number, which is the true on-disk folder."""
import pandas as pd
from pathlib import Path
from config import PROCESSED, BOUCHERON_DIR

IMAGE_ROOT = BOUCHERON_DIR / "Lat60_Lon60_Nans0_png_224"
man_path = PROCESSED / "boucheron_sequences_manifest.csv"
backup = PROCESSED / "boucheron_sequences_manifest_BEFORE_FIX.csv"

df = pd.read_csv(man_path)
df.to_csv(backup, index=False)          # keep a backup before editing
print(f"backed up original to {backup.name}")


def fix_frames(cell):
    fixed = []
    for token in str(cell).split(";"):
        token = token.strip()
        if not token:
            continue
        fname = token.split("/")[-1]         # the filename part
        folder = fname.split("_")[0]         # its leading number = real folder
        fixed.append(f"{folder}/{fname}")
    return ";".join(fixed)


df["frames"] = df["frames"].apply(fix_frames)
df.to_csv(man_path, index=False)
print(f"rewrote {len(df):,} rows in {man_path.name}")

# verify: check that the first few frames now point at real files
print("\nverification:")
ok = bad = 0
for cell in df["frames"].head(50):
    for token in str(cell).split(";"):
        p = IMAGE_ROOT / token
        if p.exists():
            ok += 1
        else:
            bad += 1
print(f"  of first 50 rows' frames: {ok} exist, {bad} missing")