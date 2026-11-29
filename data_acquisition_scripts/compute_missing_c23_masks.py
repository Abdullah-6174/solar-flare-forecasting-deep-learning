"""Compute PIL masks for the Cycle 23 referenced frames that lack one, because
the existing masks were computed against an earlier manifest. Uses the same
locked method and writes into the original cycle23 mask folder."""
import re
import numpy as np
import pandas as pd
from pathlib import Path
from astropy.io import fits
from scipy import ndimage
from config import PROCESSED, SMARP_DIR

MASK_C23 = PROCESSED / "pil_masks" / "cycle23"
FITS_C23 = SMARP_DIR / "images"
MASK_C23.mkdir(parents=True, exist_ok=True)

COMMON = 224
POS_THRESH = 0.12
NEG_THRESH = 0.12
DILATE_ITERS = 4


def compute_mask(field):
    pos = field > POS_THRESH
    neg = field < -NEG_THRESH
    if pos.sum() == 0 or neg.sum() == 0:
        return np.zeros(field.shape, dtype=np.uint8)
    pd_ = ndimage.binary_dilation(pos, iterations=DILATE_ITERS)
    nd_ = ndimage.binary_dilation(neg, iterations=DILATE_ITERS)
    return (pd_ & nd_).astype(np.uint8)


# index FITS by compact stamp
fits_index = {}
for f in FITS_C23.glob("*.fits"):
    m = re.search(r"\.(\d{8}_\d{6})_TAI", f.name)
    if m:
        fits_index[m.group(1)] = f

smarp = pd.read_csv(PROCESSED / "smarp_manifest_final.csv")
needed = set()
for cell in smarp["frames"].dropna():
    for trec in str(cell).split(";"):
        m = re.match(r"(\d{4})\.(\d{2})\.(\d{2})_(\d{2}):(\d{2}):(\d{2})", trec.strip())
        if m:
            needed.add("".join(m.groups()[:3]) + "_" + "".join(m.groups()[3:]))

computed = skipped = no_fits = 0
for stamp in needed:
    src = fits_index.get(stamp)
    if not src:
        no_fits += 1
        continue
    out = MASK_C23 / f"{src.stem}_pil.npy"
    if out.exists():
        skipped += 1
        continue
    with fits.open(src) as h:
        data = None
        for hd in h:
            if hd.data is not None:
                data = np.asarray(hd.data, np.float32)
                break
    if data is None:
        continue
    data = np.nan_to_num(data)
    peak = np.max(np.abs(data)) or 1.0
    from PIL import Image
    field = np.asarray(Image.fromarray(data / peak, mode="F")
                       .resize((COMMON, COMMON)), np.float32)
    np.save(out, compute_mask(field))
    computed += 1

print(f"referenced frames: {len(needed):,}")
print(f"masks newly computed: {computed:,}")
print(f"masks already present (skipped): {skipped:,}")
print(f"frames with no FITS: {no_fits:,}")
total = len(list(MASK_C23.glob("*.npy")))
print(f"total Cycle 23 masks on disk now: {total:,}")