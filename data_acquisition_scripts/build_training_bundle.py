"""Copy ONLY the data that training actually reads into a clean bundle, so the
upload to a rented GPU (and the submission) contains just the referenced
images, masks, and manifests, not the full raw corpus. Originals are untouched."""
import re
import shutil
import pandas as pd
from pathlib import Path
from config import PROCESSED, BOUCHERON_DIR, SMARP_DIR

BUNDLE = PROCESSED.parent / "training_bundle"
IMG_C24 = BOUCHERON_DIR / "Lat60_Lon60_Nans0_png_224"
FITS_C23 = SMARP_DIR / "images"
MASK_C24 = PROCESSED / "pil_masks" / "cycle24"
MASK_C23 = PROCESSED / "pil_masks" / "cycle23"

# destination layout (mirrors what dataset.py expects, relative to bundle root)
OUT_IMG_C24 = BUNDLE / "boucheron" / "Lat60_Lon60_Nans0_png_224"
OUT_FITS_C23 = BUNDLE / "smarp" / "images"
OUT_MASK_C24 = BUNDLE / "processed" / "pil_masks" / "cycle24"
OUT_MASK_C23 = BUNDLE / "processed" / "pil_masks" / "cycle23"
OUT_MANIFEST = BUNDLE / "processed"
for d in (OUT_IMG_C24, OUT_FITS_C23, OUT_MASK_C24, OUT_MASK_C23, OUT_MANIFEST):
    d.mkdir(parents=True, exist_ok=True)


def copy_if(src, dst):
    if src.exists() and not dst.exists():
        shutil.copy2(src, dst)
        return True
    return False


# ---- Cycle 24 Boucheron images + masks ----
bouch = pd.read_csv(PROCESSED / "boucheron_manifest_final.csv")
img_n = mask_n = miss_img = 0
for cell in bouch["frames"].dropna():
    for rel in str(cell).split(";"):
        rel = rel.strip()
        if not rel:
            continue
        folder = rel.split("/")[0]
        (OUT_IMG_C24 / folder).mkdir(parents=True, exist_ok=True)
        if copy_if(IMG_C24 / rel, OUT_IMG_C24 / rel):
            img_n += 1
        elif not (IMG_C24 / rel).exists():
            miss_img += 1
        stem = Path(rel).stem
        if copy_if(MASK_C24 / f"{stem}_pil.npy",
                   OUT_MASK_C24 / f"{stem}_pil.npy"):
            mask_n += 1
print(f"Cycle 24: copied {img_n:,} images, {mask_n:,} masks, "
      f"{miss_img} images missing")

# ---- Cycle 23 SMARP FITS + masks ----
smarp = pd.read_csv(PROCESSED / "smarp_manifest_final.csv")
# build a T_REC -> fits path index once
fits_index = {}
for f in FITS_C23.glob("*.fits"):
    m = re.search(r"\.(\d{8}_\d{6})_TAI", f.name)
    if m:
        fits_index[m.group(1)] = f
fits_n = mask23_n = 0
for cell in smarp["frames"].dropna():
    for trec in str(cell).split(";"):
        trec = trec.strip()
        m = re.match(r"(\d{4})\.(\d{2})\.(\d{2})_(\d{2}):(\d{2}):(\d{2})", trec)
        if not m:
            continue
        stamp = "".join(m.groups()[:3]) + "_" + "".join(m.groups()[3:])
        src = fits_index.get(stamp)
        if src and copy_if(src, OUT_FITS_C23 / src.name):
            fits_n += 1
        if src:
            mstem = src.stem
            if copy_if(MASK_C23 / f"{mstem}_pil.npy",
                       OUT_MASK_C23 / f"{mstem}_pil.npy"):
                mask23_n += 1
print(f"Cycle 23: copied {fits_n:,} FITS, {mask23_n:,} masks")

# ---- manifests ----
for name in ("boucheron_manifest_final.csv", "smarp_manifest_final.csv"):
    copy_if(PROCESSED / name, OUT_MANIFEST / name)
print("copied manifests")

# ---- report bundle size ----
total = sum(p.stat().st_size for p in BUNDLE.rglob("*") if p.is_file())
print(f"\ntraining_bundle total size: {total / 1e9:.2f} GB "
      f"({total / 1e6:.0f} MB)")
print(f"bundle location: {BUNDLE}")