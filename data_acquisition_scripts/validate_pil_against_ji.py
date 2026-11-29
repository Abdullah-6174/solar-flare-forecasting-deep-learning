"""Validate our computed PIL masks against Ji et al. (2023) on the overlapping
regions, and tune our (threshold, dilation) parameters to best agree with Ji.

Chain: Ji HARP folder -> NOAA number -> Boucheron folder (NOAA minus 10000).
Ji gives pos/neg polarity masks; we derive Ji's PIL the same way we derive
ours (dilate each polarity, take the overlap), so the comparison is fair."""
import glob
import re
import numpy as np
import h5py
from pathlib import Path
from PIL import Image
from scipy import ndimage
from config import PIL_DIR, BOUCHERON_DIR

BOUCHERON_ZERO = 127
COMMON = 224

# HARP -> NOAA -> Boucheron-folder (NOAA minus 10000, matching filename convention)
REGION_MAP = {
    "1064": (11349, "1349"),
    "1066": (11346, "1346"),
}
BOUCH_ROOT = BOUCHERON_DIR / "Lat60_Lon60_Nans0_png_224"


def dilate_overlap(pos, neg, iters):
    pd_ = ndimage.binary_dilation(pos, iterations=iters)
    nd_ = ndimage.binary_dilation(neg, iterations=iters)
    return pd_ & nd_

def ji_pil(h5_path, iters):
    with h5py.File(h5_path, "r") as h:
        pos = np.array(h["pos"]) > 0
        neg = np.array(h["neg"]) > 0
    line = dilate_overlap(pos, neg, iters)
    img = Image.fromarray(line.astype(np.uint8) * 255).resize(
        (COMMON, COMMON), Image.NEAREST)
    return np.asarray(img) > 0


def our_pil_from_png(png_path, thresh, iters):
    arr = np.asarray(Image.open(png_path).convert("L").resize(
        (COMMON, COMMON)), dtype=np.float32)
    field = (arr - BOUCHERON_ZERO) / max(BOUCHERON_ZERO, 255 - BOUCHERON_ZERO)
    pos = field > thresh
    neg = field < -thresh
    if pos.sum() == 0 or neg.sum() == 0:
        return np.zeros((COMMON, COMMON), dtype=bool)
    return dilate_overlap(pos, neg, iters)


def ts_from_ji(name):
    m = re.search(r"\.(\d{8}_\d{6})_TAI", name)
    return m.group(1) if m else None


def ts_from_boucheron(name):
    m = re.search(r"\.(\d{8}_\d{6})_TAI", name)
    return m.group(1) if m else None


def iou(a, b):
    inter = (a & b).sum()
    union = (a | b).sum()
    return inter / union if union > 0 else (1.0 if inter == 0 else 0.0)


def build_pairs():
    """Find (ji_file, boucheron_file) pairs at matching timestamps."""
    pairs = []
    for harp, (noaa, bfolder) in REGION_MAP.items():
        ji_dir = None
        for d in PIL_DIR.rglob(harp):
            if d.is_dir():
                ji_dir = d
                break
        if ji_dir is None:
            continue
        ji_by_ts = {}
        for f in glob.glob(str(ji_dir / "*")):
            ts = ts_from_ji(Path(f).name)
            if ts:
                ji_by_ts[ts] = f
        bouch_dir = BOUCH_ROOT / bfolder
        for f in glob.glob(str(bouch_dir / "*.png")):
            ts = ts_from_boucheron(Path(f).name)
            if ts and ts in ji_by_ts:
                pairs.append((ji_by_ts[ts], f))
    return pairs


if __name__ == "__main__":
    pairs = build_pairs()
    print(f"matched timestamp pairs across regions: {len(pairs)}")
    if not pairs:
        raise SystemExit("no matching timestamps; check region folders")

    # limit to a sample for speed
    import random
    random.seed(42)
    sample = random.sample(pairs, min(200, len(pairs)))
    print(f"validating on {len(sample)} pairs\n")

    JI_DILATE = 4
    best = None
    for thresh in (0.05, 0.08, 0.10, 0.12, 0.15):
        for iters in (4, 6, 8):
            scores = []
            for ji_f, b_f in sample:
                ji_mask = ji_pil(ji_f, JI_DILATE)
                our_mask = our_pil_from_png(b_f, thresh, iters)
                scores.append(iou(ji_mask, our_mask))
            mean_iou = float(np.mean(scores))
            print(f"  thresh={thresh:.2f} dilate={iters} -> "
                  f"mean IoU {mean_iou:.3f}")
            if best is None or mean_iou > best[0]:
                best = (mean_iou, thresh, iters)
    print(f"\nBEST: mean IoU {best[0]:.3f} at "
          f"threshold={best[1]}, dilation={best[2]}")