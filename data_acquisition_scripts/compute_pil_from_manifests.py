"""Compute PIL masks ONLY for the images referenced in the sequence manifests,
so we do not waste time on images that training never uses. Reuses the same
locked detection method and parameters as compute_pil.py."""
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage
from astropy.io import fits
from config import BOUCHERON_DIR, SMARP_DIR, PROCESSED

COMMON_SIZE = 224
BOUCHERON_ZERO = 127
POS_THRESH = 0.12
NEG_THRESH = 0.12
DILATE_ITERS = 4

PIL_DIR = PROCESSED / "pil_masks"
(PIL_DIR / "cycle24").mkdir(parents=True, exist_ok=True)
(PIL_DIR / "cycle23").mkdir(parents=True, exist_ok=True)

BOUCH_ROOT = BOUCHERON_DIR / "Lat60_Lon60_Nans0_png_224"
SMARP_IMG = SMARP_DIR / "images"


def compute_mask(field):
    pos = field > POS_THRESH
    neg = field < -NEG_THRESH
    if pos.sum() == 0 or neg.sum() == 0:
        return np.zeros(field.shape, dtype=np.uint8)
    pd_ = ndimage.binary_dilation(pos, iterations=DILATE_ITERS)
    nd_ = ndimage.binary_dilation(neg, iterations=DILATE_ITERS)
    return (pd_ & nd_).astype(np.uint8)


def resize_signed(field):
    img = Image.fromarray(field.astype(np.float32), mode="F")
    return np.asarray(img.resize((COMMON_SIZE, COMMON_SIZE), Image.BILINEAR),
                      dtype=np.float32)


def frames_in_manifest(path, col="frames"):
    if not path.exists():
        print("manifest not found:", path.name)
        return []
    df = pd.read_csv(path)
    frames = set()
    for cell in df[col].dropna():
        for token in str(cell).split(";"):
            token = token.strip()
            if token:
                frames.add(token)
    return sorted(frames)


def do_boucheron():
    frames = frames_in_manifest(PROCESSED / "boucheron_sequences_manifest.csv")
    print(f"Cycle 24: {len(frames):,} unique frames referenced")
    out_root = PIL_DIR / "cycle24"
    done = 0
    for relpath in frames:
        # relpath is like "1349/1349_hmi...._224.png"
        name = Path(relpath).stem
        out = out_root / f"{name}_pil.npy"
        if out.exists():
            continue
        img_path = BOUCH_ROOT / relpath
        if not img_path.exists():
            continue
        arr = np.asarray(Image.open(img_path).convert("L"), dtype=np.float32)
        field = (arr - BOUCHERON_ZERO) / max(BOUCHERON_ZERO,
                                             255 - BOUCHERON_ZERO)
        mask = compute_mask(resize_signed(field))
        np.save(out, mask)
        done += 1
        if done % 2000 == 0:
            print(f"  {done:,} / {len(frames):,}")
    print(f"  Cycle 24 done, {done:,} new masks")


def do_smarp():
    frames = frames_in_manifest(PROCESSED / "smarp_sequences_manifest.csv")
    print(f"Cycle 23: {len(frames):,} unique T_REC frames referenced")
    out_root = PIL_DIR / "cycle23"
    # SMARP images are FITS on disk; match by T_REC in the filename.
    import glob
    fits_by_trec = {}
    for f in glob.glob(str(SMARP_IMG / "*.fits")):
        stem = Path(f).stem
        fits_by_trec[stem] = f          # will refine matching below
    done = 0
    for trec in frames:
        # T_REC like 2001.01.01_00:00:00_TAI -> match against filename
        key = trec.replace(":", "").replace("_TAI", "")
        match = None
        for stem, path in fits_by_trec.items():
            if key.replace(".", "").replace("_", "") in \
               stem.replace(".", "").replace("_", ""):
                match = path
                break
        if match is None:
            continue
        name = Path(match).stem
        out = out_root / f"{name}_pil.npy"
        if out.exists():
            continue
        with fits.open(match) as hdul:
            data = None
            for hdu in hdul:
                if hdu.data is not None:
                    data = np.asarray(hdu.data, dtype=np.float32)
                    break
        if data is None:
            continue
        data = np.nan_to_num(data, nan=0.0)
        peak = np.max(np.abs(data))
        if peak > 0:
            data = data / peak
        mask = compute_mask(resize_signed(data))
        np.save(out, mask)
        done += 1
        if done % 500 == 0:
            print(f"  {done:,} / {len(frames):,}")
    print(f"  Cycle 23 done, {done:,} new masks")


if __name__ == "__main__":
    do_boucheron()
    do_smarp()