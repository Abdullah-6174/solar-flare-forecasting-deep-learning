"""Remove any Boucheron sequence that references the known corrupt image, so
the manifest contains only sequences whose frames all have valid images and
masks. Backs up the manifest first."""
import pandas as pd
from config import PROCESSED

CORRUPT = "2720_hmi.M_720s.20180827_014800_TAI.3.magnetogram_224"

man_path = PROCESSED / "boucheron_sequences_manifest.csv"
backup = PROCESSED / "boucheron_sequences_manifest_BEFORE_CLEAN.csv"

df = pd.read_csv(man_path)
df.to_csv(backup, index=False)
print(f"backed up to {backup.name} ({len(df):,} rows)")

def references_corrupt(cell):
    return CORRUPT in str(cell)

mask = df["frames"].apply(references_corrupt)
n_bad = int(mask.sum())
print(f"sequences referencing the corrupt image: {n_bad}")

df_clean = df[~mask].reset_index(drop=True)
# reassign sequence_id so it stays contiguous
if "sequence_id" in df_clean.columns:
    df_clean["sequence_id"] = range(len(df_clean))

df_clean.to_csv(man_path, index=False)
print(f"wrote cleaned manifest: {len(df_clean):,} rows "
      f"(removed {len(df) - len(df_clean)})")

# report new flaring/quiet balance so we can confirm nothing important was lost
if "is_flaring" in df_clean.columns:
    fl = int(df_clean["is_flaring"].sum())
    print(f"remaining flaring sequences: {fl:,}, "
          f"quiet: {len(df_clean) - fl:,}")