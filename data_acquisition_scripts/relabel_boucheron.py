"""Relabel the Boucheron reduced-resolution SHARP (Cycle 24) images with our
own M-class 24 and 48 hour rule, using the SAME GOES Cycle-24 flare list and
the SAME rule applied to SHARP/SMARP parameters, so all labels are consistent.

Reads image filenames of the form:
    NNNN_hmi.M_720s.YYYYMMDD_HHMMSS_TAI.1.magnetogram_224.png
and writes processed/boucheron_labelled.csv with one row per image."""
import re
import glob
import pandas as pd
from config import (BOUCHERON_DIR, GOES_DIR, PROCESSED,
                    HORIZONS_H, FLARE_THRESHOLD_CLASS)

PROCESSED.mkdir(parents=True, exist_ok=True)
_CLASS_RANK = {"A": 0, "B": 1, "C": 2, "M": 3, "X": 4}
_PRE_GOES16_SCALE = 1.0 / 0.7          # same reconciliation as build_labels.py

# The image folder extracted from the tar.gz.
IMAGE_ROOT = BOUCHERON_DIR / "Lat60_Lon60_Nans0_png_224"

# Parse NOAA number and timestamp from a filename.
_FNAME_RE = re.compile(
    r"^(\d+)_hmi\.M_720s\.(\d{8}_\d{6})_TAI.*\.png$")


def goes_magnitude(cls, scale=1.0):
    if not isinstance(cls, str) or not cls or cls[0] not in _CLASS_RANK:
        return -1.0
    base = _CLASS_RANK[cls[0]]
    try:
        coeff = float(cls[1:]) if len(cls) > 1 else 1.0
    except ValueError:
        coeff = 1.0
    return base + (coeff * scale) / 10.0


def load_flares(path):
    df = pd.read_csv(path)
    if "frm_name" in df.columns:
        df = df[df["frm_name"].astype(str).str.contains("SWPC", case=False,
                                                        na=False)]
    df["peak"] = pd.to_datetime(df["event_peaktime"], errors="coerce")
    df["ar"] = pd.to_numeric(df["ar_noaanum"], errors="coerce")
    df["mag"] = df["fl_goescls"].apply(lambda c: goes_magnitude(
        c, _PRE_GOES16_SCALE))
    df = df.dropna(subset=["peak", "ar"])
    df = df[df["ar"] > 0]
    df["peak_min"] = df["peak"].dt.floor("min")
    df = (df.sort_values("mag", ascending=False)
            .drop_duplicates(subset=["ar", "peak_min"], keep="first"))
    return df


def relabel():
    out_csv = PROCESSED / "boucheron_labelled.csv"
    if out_csv.exists():
        print(f"skip {out_csv.name} (already exists)")
        return

    if not IMAGE_ROOT.exists():
        raise SystemExit(f"image folder not found: {IMAGE_ROOT}")

    flares = load_flares(GOES_DIR / "goes_flares_cycle24.csv")
    by_ar = {ar: g.sort_values("peak") for ar, g in flares.groupby("ar")}
    threshold = _CLASS_RANK[FLARE_THRESHOLD_CLASS]

    paths = glob.glob(str(IMAGE_ROOT / "*" / "*.png"))
    print(f"found {len(paths):,} images; labelling ...")

    rows = []
    skipped = 0
    for p in paths:
        name = p.replace("\\", "/").split("/")[-1]
        m = _FNAME_RE.match(name)
        if not m:
            skipped += 1
            continue
        ar = int(m.group(1)) + 10000    # Boucheron strips the leading 1;
        #                                 flare list uses 5-digit NOAA numbers
        t0 = pd.to_datetime(m.group(2), format="%Y%m%d_%H%M%S")
        entry = {"NOAA_AR": ar, "T_REC": m.group(2),
                 "time": t0, "filename": name,
                 "relpath": f"{ar}/{name}"}
        cand = by_ar.get(ar)
        for h in HORIZONS_H:
            entry[f"label_{h}h"] = 0
            entry[f"maxclass_{h}h"] = ""
            if cand is None:
                continue
            window = cand[(cand["peak"] > t0) &
                          (cand["peak"] <= t0 + pd.Timedelta(hours=h))]
            if window.empty:
                continue
            top = window.loc[window["mag"].idxmax()]
            entry[f"maxclass_{h}h"] = top["fl_goescls"]
            if _CLASS_RANK.get(str(top["fl_goescls"])[:1], -1) >= threshold:
                entry[f"label_{h}h"] = 1
        rows.append(entry)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    pos = {h: int(df[f"label_{h}h"].sum()) for h in HORIZONS_H}
    print(f"wrote {len(df):,} labelled images to {out_csv.name}; "
          f"positives {pos}; unparsed filenames skipped: {skipped}")


if __name__ == "__main__":
    relabel()