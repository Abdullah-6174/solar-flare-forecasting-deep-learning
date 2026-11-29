"""PyTorch Dataset and split logic for the dual-branch flare forecaster.

Cycle 24 (Boucheron) is the train/validation source, split BY REGION to
prevent leakage. Cycle 23 (SMARP) is the held-out test cycle. Parameter
standardization is computed from the TRAIN split only, then applied to all.

Each item returns:
  images : (16, 1, 224, 224)  magnetogram sequence, normalized to [0,1]
  masks  : (16, 1, 224, 224)  PIL mask sequence (binary)
  params : (16, 4)            standardized scalar parameter time series
  label  : (2,)               [label_24h, label_48h]
"""
import re
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from PIL import Image
from astropy.io import fits
from torch.utils.data import Dataset
from config import PROCESSED, BOUCHERON_DIR, SMARP_DIR

COMMON = 224
BOUCH_IMG = BOUCHERON_DIR / "Lat60_Lon60_Nans0_png_224"
SMARP_IMG = SMARP_DIR / "images"
MASK_C24 = PROCESSED / "pil_masks" / "cycle24"
MASK_C23 = PROCESSED / "pil_masks" / "cycle23"


def parse_param_series(cell, n_params=4):
    frames = []
    for token in str(cell).split(";"):
        parts = [p.strip() for p in token.split(",")]
        vals = [float(p) if p not in ("", "nan") else 0.0 for p in parts]
        vals = (vals + [0.0] * n_params)[:n_params]
        frames.append(vals)
    return np.array(frames, dtype=np.float32)


def region_split(manifest, region_col, val_fraction=0.2, seed=42):
    regions = manifest[region_col].unique()
    rng = np.random.RandomState(seed)
    rng.shuffle(regions)
    n_val = int(len(regions) * val_fraction)
    val_regions = set(regions[:n_val])
    train = manifest[~manifest[region_col].isin(val_regions)].reset_index(drop=True)
    val = manifest[manifest[region_col].isin(val_regions)].reset_index(drop=True)
    return train, val


def compute_param_stats(manifest):
    allp = np.concatenate(
        [parse_param_series(c) for c in manifest["param_series"]], axis=0)
    allp = allp.astype(np.float64)              # avoid float32 overflow
    mean = allp.mean(axis=0)
    std = allp.std(axis=0)
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def smarp_trec_to_stamp(trec):
    """Convert a SMARP T_REC to the compact YYYYMMDD_HHMMSS stamp used in the
    FITS filenames. Mirrors the proven matching from mask computation."""
    m = re.match(r"(\d{4})\.(\d{2})\.(\d{2})_(\d{2}):(\d{2}):(\d{2})", str(trec))
    if not m:
        return None
    return (f"{m.group(1)}{m.group(2)}{m.group(3)}_"
            f"{m.group(4)}{m.group(5)}{m.group(6)}")


class FlareSequenceDataset(Dataset):
    def __init__(self, manifest, cycle, param_mean, param_std):
        self.m = manifest.reset_index(drop=True)
        self.cycle = cycle
        self.mean = param_mean
        self.std = param_std
        if cycle == "cycle24":
            self.img_root, self.mask_root = BOUCH_IMG, MASK_C24
        else:
            self.img_root, self.mask_root = SMARP_IMG, MASK_C23
            # pre-index SMARP FITS by compact stamp for fast, reliable lookup
            self._fits_index = {}
            for f in self.img_root.glob("*.fits"):
                mm = re.search(r"\.(\d{8}_\d{6})_TAI", f.name)
                if mm:
                    self._fits_index[mm.group(1)] = f

    def __len__(self):
        return len(self.m)

    def _blank(self):
        return (np.zeros((COMMON, COMMON), np.float32),
                np.zeros((COMMON, COMMON), np.float32))

    def _load_c24(self, relpath):
        try:
            img = np.asarray(Image.open(self.img_root / relpath).convert("L")
                             .resize((COMMON, COMMON)), dtype=np.float32) / 255.0
        except Exception:
            img = np.zeros((COMMON, COMMON), np.float32)
        stem = Path(relpath).stem
        mp = self.mask_root / f"{stem}_pil.npy"
        try:
            mask = (np.load(mp).astype(np.float32) if mp.exists()
                    else np.zeros((COMMON, COMMON), np.float32))
        except Exception:
            mask = np.zeros((COMMON, COMMON), np.float32)
        return img, mask

    def _load_c23(self, trec):
        stamp = smarp_trec_to_stamp(trec)
        if stamp is None or stamp not in self._fits_index:
            return self._blank()
        fpath = self._fits_index[stamp]
        with fits.open(fpath) as h:
            data = None
            for hd in h:
                if hd.data is not None:
                    data = np.asarray(hd.data, np.float32)
                    break
        if data is None:
            return self._blank()
        data = np.nan_to_num(data)
        peak = np.max(np.abs(data)) or 1.0
        img = np.asarray(Image.fromarray(data / peak, mode="F")
                         .resize((COMMON, COMMON)), np.float32)
        rng = img.max() - img.min()
        img = (img - img.min()) / (rng + 1e-6)
        stem = fpath.stem
        mp = self.mask_root / f"{stem}_pil.npy"
        try:
            mask = (np.load(mp).astype(np.float32) if mp.exists()
                    else np.zeros((COMMON, COMMON), np.float32))
        except Exception:
            mask = np.zeros((COMMON, COMMON), np.float32)
        return img, mask

    def __getitem__(self, i):
        row = self.m.iloc[i]
        frames = str(row["frames"]).split(";")
        imgs, masks = [], []
        for f in frames:
            img, mask = (self._load_c24(f) if self.cycle == "cycle24"
                         else self._load_c23(f))
            imgs.append(img)
            masks.append(mask)
        imgs = torch.from_numpy(np.stack(imgs)).unsqueeze(1)
        masks = torch.from_numpy(np.stack(masks)).unsqueeze(1)
        params = parse_param_series(row["param_series"])
        params = torch.from_numpy((params - self.mean) / self.std)
        label = torch.tensor([float(row["label_24h"]),
                              float(row["label_48h"])], dtype=torch.float32)
        return imgs, masks, params, label


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    bouch = pd.read_csv(PROCESSED / "boucheron_manifest_final.csv")
    smarp = pd.read_csv(PROCESSED / "smarp_manifest_final.csv")

    train_m, val_m = region_split(bouch, "NOAA_AR", val_fraction=0.2)
    print(f"train sequences: {len(train_m):,} "
          f"(flaring {int(train_m['is_flaring'].sum())})")
    print(f"val sequences:   {len(val_m):,} "
          f"(flaring {int(val_m['is_flaring'].sum())})")
    print(f"test (Cycle 23): {len(smarp):,} "
          f"(flaring {int(smarp['is_flaring'].sum())})")

    mean, std = compute_param_stats(train_m)
    print(f"param mean: {mean}")
    print(f"param std:  {std}")

    # test one Cycle 24 batch
    tr = FlareSequenceDataset(train_m, "cycle24", mean, std)
    imgs, masks, params, label = next(iter(DataLoader(tr, batch_size=2,
                                                      shuffle=True)))
    print("\nCycle 24 batch:")
    print(f"  images {imgs.shape}  masks {masks.shape}  "
          f"params {params.shape}  labels {label.shape}")

    # test one Cycle 23 batch (the SMARP matcher)
    te = FlareSequenceDataset(smarp, "cycle23", mean, std)
    imgs2, masks2, params2, label2 = next(iter(DataLoader(te, batch_size=2)))
    print("Cycle 23 batch:")
    print(f"  images {imgs2.shape}  masks {masks2.shape}  "
          f"params {params2.shape}  labels {label2.shape}")
    # confirm SMARP images actually loaded (not all blank)
    print(f"  Cycle 23 image tensor mean (should be > 0): "
          f"{imgs2.mean().item():.4f}")