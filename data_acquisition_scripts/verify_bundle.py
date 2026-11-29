"""Verify the training_bundle is self-sufficient and complete, as it will be
the ONLY data on the rented GPU. Checks every referenced image, FITS, and mask
resolves inside the bundle, params and labels are well-formed, counts match the
locked values, and masks contain sensible content."""
import re
import random
import numpy as np
import pandas as pd
from pathlib import Path
from config import PROCESSED

BUNDLE = PROCESSED.parent / "training_bundle"
IMG_C24 = BUNDLE / "boucheron" / "Lat60_Lon60_Nans0_png_224"
FITS_C23 = BUNDLE / "smarp" / "images"
MASK_C24 = BUNDLE / "processed" / "pil_masks" / "cycle24"
MASK_C23 = BUNDLE / "processed" / "pil_masks" / "cycle23"
MAN = BUNDLE / "processed"

EXPECT = {"cycle24": (13636, 2969), "cycle23": (382, 35)}
problems = []

print("bundle root:", BUNDLE)
print("bundle exists:", BUNDLE.exists())

# ---- manifests present ----
for name in ("boucheron_manifest_final.csv", "smarp_manifest_final.csv"):
    p = MAN / name
    print(f"manifest {name}: {'present' if p.exists() else 'MISSING'}")
    if not p.exists():
        problems.append(f"missing manifest {name}")

# ---- Cycle 24 ----
print("\n===== CYCLE 24 in bundle =====")
df = pd.read_csv(MAN / "boucheron_manifest_final.csv")
total, flaring = len(df), int(df["is_flaring"].sum())
print(f"sequences {total:,} (expect {EXPECT['cycle24'][0]:,}) | "
      f"flaring {flaring:,} (expect {EXPECT['cycle24'][1]:,})")
if (total, flaring) != EXPECT["cycle24"]:
    problems.append("Cycle24 counts differ from locked values")
mi = mm = bp = 0
for _, row in df.iterrows():
    frames = str(row["frames"]).split(";")
    for rel in frames:
        rel = rel.strip()
        if not (IMG_C24 / rel).exists():
            mi += 1
        if not (MASK_C24 / f"{Path(rel).stem}_pil.npy").exists():
            mm += 1
    ps = str(row["param_series"]).split(";")
    if len(ps) != len(frames) or any(len(x.split(",")) != 4 for x in ps):
        bp += 1
print(f"missing images {mi:,} | missing masks {mm:,} | malformed params {bp:,}")
if mi: problems.append(f"Cycle24 bundle: {mi} missing images")
if mm: problems.append(f"Cycle24 bundle: {mm} missing masks")
if bp: problems.append(f"Cycle24 bundle: {bp} malformed params")

# ---- Cycle 23 ----
print("\n===== CYCLE 23 in bundle =====")
df2 = pd.read_csv(MAN / "smarp_manifest_final.csv")
total2, flaring2 = len(df2), int(df2["is_flaring"].sum())
print(f"sequences {total2:,} (expect {EXPECT['cycle23'][0]:,}) | "
      f"flaring {flaring2:,} (expect {EXPECT['cycle23'][1]:,})")
if (total2, flaring2) != EXPECT["cycle23"]:
    problems.append("Cycle23 counts differ from locked values")
fits_index = {}
for f in FITS_C23.glob("*.fits"):
    m = re.search(r"\.(\d{8}_\d{6})_TAI", f.name)
    if m:
        fits_index[m.group(1)] = f
mf = mm2 = bp2 = 0
for _, row in df2.iterrows():
    frames = str(row["frames"]).split(";")
    for trec in frames:
        m = re.match(r"(\d{4})\.(\d{2})\.(\d{2})_(\d{2}):(\d{2}):(\d{2})",
                     trec.strip())
        if not m:
            mf += 1; continue
        stamp = "".join(m.groups()[:3]) + "_" + "".join(m.groups()[3:])
        src = fits_index.get(stamp)
        if not src:
            mf += 1; continue
        if not (MASK_C23 / f"{src.stem}_pil.npy").exists():
            mm2 += 1
    ps = str(row["param_series"]).split(";")
    if len(ps) != len(frames) or any(len(x.split(",")) != 4 for x in ps):
        bp2 += 1
print(f"missing FITS {mf:,} | missing masks {mm2:,} | malformed params {bp2:,}")
if mf: problems.append(f"Cycle23 bundle: {mf} missing FITS")
if mm2: problems.append(f"Cycle23 bundle: {mm2} missing masks")
if bp2: problems.append(f"Cycle23 bundle: {bp2} malformed params")

# ---- mask content sample (random, both cycles) ----
print("\n===== mask content (random sample) =====")
for folder, name in ((MASK_C24, "cycle24"), (MASK_C23, "cycle23")):
    files = list(folder.glob("*.npy"))
    if not files:
        print(f"{name}: NO masks in bundle"); problems.append(f"{name}: no masks")
        continue
    random.seed(1)
    s = random.sample(files, min(200, len(files)))
    nz = sum(1 for f in s if np.load(f).sum() > 0)
    print(f"{name}: {len(files):,} masks, of {len(s)} sampled "
          f"{nz} have content, {len(s)-nz} blank")

# ---- total bundle size ----
size = sum(p.stat().st_size for p in BUNDLE.rglob("*") if p.is_file())
print(f"\nbundle total size: {size/1e9:.2f} GB")

print("\n" + "=" * 55)
if problems:
    print("PROBLEMS FOUND:")
    for p in problems:
        print("  -", p)
else:
    print("BUNDLE VERIFIED. Self-sufficient and ready to compress and upload.")
print("=" * 55)