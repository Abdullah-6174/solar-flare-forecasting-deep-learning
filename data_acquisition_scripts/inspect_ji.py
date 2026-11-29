"""Inspect the locally extracted Ji HDF5 files: show their internal structure,
identify the PIL raster, and check which of the downloaded HARP regions map to
NOAA regions present in our SHARP metadata (and thus our Boucheron images)."""
import glob
import h5py
import pandas as pd
from pathlib import Path
from config import PIL_DIR, SHARP_DIR

# find the HARP folders (4-digit names) anywhere under raw/pil
harp_dirs = [p for p in PIL_DIR.rglob("*") if p.is_dir() and p.name.isdigit()]
print(f"HARP folders found: {[d.name for d in harp_dirs]}")

# 1. inspect the structure of one HDF5 file
sample_files = []
for d in harp_dirs:
    fs = sorted(glob.glob(str(d / "*")))
    if fs:
        sample_files.append(fs[0])

if sample_files:
    f0 = sample_files[0]
    print(f"\n=== structure of {Path(f0).name} ===")
    try:
        with h5py.File(f0, "r") as h:
            def show(name, obj):
                if isinstance(obj, h5py.Dataset):
                    print(f"  dataset: {name}  shape={obj.shape} "
                          f"dtype={obj.dtype}")
                else:
                    print(f"  group:   {name}")
            h.visititems(show)
            print("  root attrs:", dict(h.attrs))
    except Exception as exc:                       # noqa: BLE001
        print("  could not open:", exc)

# 2. how many files per HARP folder
print("\nfiles per HARP folder:")
for d in harp_dirs:
    n = len(glob.glob(str(d / "*")))
    print(f"  HARP {d.name}: {n} files")

# 3. do these HARPs map to NOAA regions we have in SHARP metadata?
print("\nmapping HARP -> NOAA from SHARP metadata:")
harp_nums = {int(d.name) for d in harp_dirs}
mapping = {}
for f in sorted(glob.glob(str(SHARP_DIR / "sharp_params_*.csv"))):
    try:
        df = pd.read_csv(f, usecols=["HARPNUM", "NOAA_ARS"])
    except Exception:                              # noqa: BLE001
        continue
    hit = df[df["HARPNUM"].isin(harp_nums)]
    for _, row in hit.iterrows():
        h = int(row["HARPNUM"])
        noaa = str(row["NOAA_ARS"])
        if h not in mapping and noaa and noaa != "nan":
            mapping[h] = noaa
for h in sorted(harp_nums):
    print(f"  HARP {h} -> NOAA {mapping.get(h, 'NOT FOUND in SHARP meta')}")