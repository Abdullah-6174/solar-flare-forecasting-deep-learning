"""Compute PIL masks for ONLY the Cycle 24 frames listed as missing in
cycle24_missing_masks.txt. Uses the same locked method and parameters."""
import numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage
from config import BOUCHERON_DIR, PROCESSED

COMMON_SIZE = 224
BOUCHERON_ZERO = 127
POS_THRESH = 0.12
NEG_THRESH = 0.12
DILATE_ITERS = 4

IMAGE_ROOT = BOUCHERON_DIR / "Lat60_Lon60_Nans0_png_224"
OUT_DIR = PROCESSED / "pil_masks" / "cycle24"
OUT_DIR.mkdir(parents=True, exist_ok=True)

missing_file = PROCESSED / "cycle24_missing_masks.txt"
stems = [s.strip() for s in missing_file.read_text(encoding="utf-8").splitlines()
         if s.strip()]
print(f"{len(stems):,} missing masks to compute")


def compute_mask(field):
    pos = field > POS_THRESH
    neg = field < -NEG_THRESH
    if pos.sum() == 0 or neg.sum() == 0:
        return np.zeros(field.shape, dtype=np.uint8)
    pd_ = ndimage.binary_dilation(pos, iterations=DILATE_ITERS)
    nd_ = ndimage.binary_dilation(neg, iterations=DILATE_ITERS)
    return (pd_ & nd_).astype(np.uint8)


done = skipped = 0
for stem in stems:
    out = OUT_DIR / f"{stem}_pil.npy"
    if out.exists():
        continue
    folder = stem.split("_")[0]                 # filename leading number = folder
    img_path = IMAGE_ROOT / folder / f"{stem}.png"
    if not img_path.exists():
        skipped += 1
        continue
    try:
        arr = np.asarray(Image.open(img_path).convert("L"), dtype=np.float32)
    except Exception as exc:                       # noqa: BLE001
        print(f"  unreadable image, skipping: {img_path.name} ({exc})")
        skipped += 1
        continue
    field = (arr - BOUCHERON_ZERO) / max(BOUCHERON_ZERO, 255 - BOUCHERON_ZERO)
    img = Image.fromarray(field.astype(np.float32), mode="F").resize(
        (COMMON_SIZE, COMMON_SIZE), Image.BILINEAR)
    mask = compute_mask(np.asarray(img, dtype=np.float32))
    np.save(out, mask)
    done += 1
    if done % 5000 == 0:
        print(f"  {done:,} / {len(stems):,}")

print(f"done: {done:,} computed, {skipped:,} skipped (image not found)")