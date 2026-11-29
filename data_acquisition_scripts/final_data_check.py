"""Final pre-training verification. Checks that every sequence has all its
images, masks, parameters, and labels, and that the flaring/non-flaring counts
match the locked expected values. Reports anything that would corrupt training."""
import re
import numpy as np
import pandas as pd
from pathlib import Path
from config import PROCESSED, BOUCHERON_DIR, SMARP_DIR

IMG_C24 = BOUCHERON_DIR / "Lat60_Lon60_Nans0_png_224"
FITS_C23 = SMARP_DIR / "images"
MASK_C24 = PROCESSED / "pil_masks" / "cycle24"
MASK_C23 = PROCESSED / "pil_masks" / "cycle23"

# locked expected counts from the finalised manifests
EXPECT = {
    "cycle24": {"total": 13636, "flaring": 2969, "quiet": 10667},
    "cycle23": {"total": 382, "flaring": 35, "quiet": 347},
}

problems = []


def check_counts(name, df):
    total = len(df)
    flaring = int(df["is_flaring"].sum())
    quiet = total - flaring
    exp = EXPECT[name]
    print(f"counts -> total {total:,} (expect {exp['total']:,}) | "
          f"flaring {flaring:,} (expect {exp['flaring']:,}) | "
          f"quiet {quiet:,} (expect {exp['quiet']:,})")
    # also cross-check flaring vs the label columns
    lab_pos_24 = int((df["label_24h"] == 1).sum())
    lab_pos_48 = int((df["label_48h"] == 1).sum())
    print(f"label positives -> 24h {lab_pos_24:,} | 48h {lab_pos_48:,}")
    if total != exp["total"]:
        problems.append(f"{name}: total {total} != expected {exp['total']}")
    if flaring != exp["flaring"]:
        problems.append(f"{name}: flaring {flaring} != expected {exp['flaring']}")
    if quiet != exp["quiet"]:
        problems.append(f"{name}: quiet {quiet} != expected {exp['quiet']}")
    # is_flaring should equal (label_24h OR label_48h) in most schemes; report if not
    derived = int(((df["label_24h"] == 1) | (df["label_48h"] == 1)).sum())
    if derived != flaring:
        print(f"  note: is_flaring ({flaring}) differs from "
              f"(label_24h OR label_48h) ({derived}) -- verify this is expected")


def check_boucheron():
    print("\n===== CYCLE 24 (Boucheron, train/val) =====")
    df = pd.read_csv(PROCESSED / "boucheron_manifest_final.csv")
    check_counts("cycle24", df)
    missing_img = missing_mask = bad_param = bad_label = 0
    frame_counts = []
    for _, row in df.iterrows():
        frames = str(row["frames"]).split(";")
        frame_counts.append(len(frames))
        for rel in frames:
            rel = rel.strip()
            if not (IMG_C24 / rel).exists():
                missing_img += 1
            stem = Path(rel).stem
            if not (MASK_C24 / f"{stem}_pil.npy").exists():
                missing_mask += 1
        ps = str(row["param_series"]).split(";")
        if len(ps) != len(frames):
            bad_param += 1
        else:
            for fr in ps:
                if len(fr.split(",")) != 4:
                    bad_param += 1
                    break
        if row["label_24h"] not in (0, 1) or row["label_48h"] not in (0, 1):
            bad_label += 1
    print(f"frames per sequence: min {min(frame_counts)} max {max(frame_counts)} "
          f"(expect 16)")
    print(f"missing images: {missing_img:,} | missing masks: {missing_mask:,} | "
          f"malformed params: {bad_param:,} | bad labels: {bad_label:,}")
    if missing_img: problems.append(f"Cycle24: {missing_img} missing images")
    if missing_mask: problems.append(f"Cycle24: {missing_mask} missing masks")
    if bad_param: problems.append(f"Cycle24: {bad_param} malformed param_series")
    if bad_label: problems.append(f"Cycle24: {bad_label} bad labels")
    if any(c != 16 for c in frame_counts):
        problems.append("Cycle24: some sequences not 16 frames")


def check_smarp():
    print("\n===== CYCLE 23 (SMARP, test) =====")
    df = pd.read_csv(PROCESSED / "smarp_manifest_final.csv")
    check_counts("cycle23", df)
    fits_index = {}
    for f in FITS_C23.glob("*.fits"):
        m = re.search(r"\.(\d{8}_\d{6})_TAI", f.name)
        if m:
            fits_index[m.group(1)] = f
    missing_fits = missing_mask = bad_param = bad_label = 0
    frame_counts = []
    for _, row in df.iterrows():
        frames = str(row["frames"]).split(";")
        frame_counts.append(len(frames))
        for trec in frames:
            m = re.match(r"(\d{4})\.(\d{2})\.(\d{2})_(\d{2}):(\d{2}):(\d{2})",
                         trec.strip())
            if not m:
                missing_fits += 1
                continue
            stamp = "".join(m.groups()[:3]) + "_" + "".join(m.groups()[3:])
            src = fits_index.get(stamp)
            if not src:
                missing_fits += 1
                continue
            if not (MASK_C23 / f"{src.stem}_pil.npy").exists():
                missing_mask += 1
        ps = str(row["param_series"]).split(";")
        if len(ps) != len(frames):
            bad_param += 1
        if row["label_24h"] not in (0, 1) or row["label_48h"] not in (0, 1):
            bad_label += 1
    print(f"frames per sequence: min {min(frame_counts)} max {max(frame_counts)} "
          f"(expect 16)")
    print(f"missing FITS: {missing_fits:,} | missing masks: {missing_mask:,} | "
          f"malformed params: {bad_param:,} | bad labels: {bad_label:,}")
    if missing_fits: problems.append(f"Cycle23: {missing_fits} missing FITS")
    if missing_mask: problems.append(f"Cycle23: {missing_mask} missing masks")
    if bad_param: problems.append(f"Cycle23: {bad_param} malformed param_series")
    if bad_label: problems.append(f"Cycle23: {bad_label} bad labels")


def check_mask_content():
    print("\n===== MASK CONTENT SANITY =====")
    for folder, name in ((MASK_C24, "cycle24"), (MASK_C23, "cycle23")):
        files = list(folder.glob("*.npy"))
        if not files:
            print(f"{name}: NO mask files"); continue
        m = np.load(files[0])
        print(f"{name}: shape {m.shape}, unique {np.unique(m)[:5]}, "
              f"positive pixels {int(m.sum())}")


check_boucheron()
check_smarp()
check_mask_content()

print("\n" + "=" * 55)
if problems:
    print("PROBLEMS FOUND:")
    for p in problems:
        print("  -", p)
else:
    print("ALL CHECKS PASSED. Data complete, consistent, and counts match.")
print("=" * 55)