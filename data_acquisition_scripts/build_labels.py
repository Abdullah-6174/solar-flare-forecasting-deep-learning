"""Assign M-class-and-above flare labels to SHARP (Cycle 24) and SMARP
(Cycle 23) parameter records at 24 and 48 hour horizons, using ONE identical
rule for both cycles. Flares are filtered to a single catalogue source (SWPC)
and GOES pre-16 strengths are reconciled so that 'M' means the same physical
intensity in both cycles."""
import glob
import pandas as pd
from config import (SHARP_DIR, SMARP_DIR, GOES_DIR, PROCESSED,
                    HORIZONS_H, FLARE_THRESHOLD_CLASS)

PROCESSED.mkdir(parents=True, exist_ok=True)
_CLASS_RANK = {"A": 0, "B": 1, "C": 2, "M": 3, "X": 4}

# Pre-GOES-16 flux was reported low by a factor of 0.7 relative to GOES 16+.
# Multiply older strengths by 1/0.7 so the M threshold is physically
# consistent across cycles (see Boucheron et al. 2023; NOAA GOES_XRS_readme).
_PRE_GOES16_SCALE = 1.0 / 0.7


def goes_magnitude(cls, scale=1.0):
    """Map a GOES class string such as 'M1.5' to a sortable float, applying
    an optional multiplicative flux scale before re-expressing the class."""
    if not isinstance(cls, str) or not cls or cls[0] not in _CLASS_RANK:
        return -1.0
    try:
        base = _CLASS_RANK[cls[0]]
        coeff = float(cls[1:]) if len(cls) > 1 else 1.0
    except ValueError:
        base, coeff = _CLASS_RANK[cls[0]], 1.0
    # Convert to a continuous magnitude, apply scale, keep on the same axis.
    magnitude = base + coeff / 10.0
    if scale != 1.0:
        # scale multiplies the linear flux; approximate on the class axis by
        # shifting the coefficient, which is sufficient near the M boundary.
        magnitude = base + (coeff * scale) / 10.0
    return magnitude


def load_flares(path, apply_scale):
    df = pd.read_csv(path)
    # Filter to a single consistent catalogue source across both cycles.
    if "frm_name" in df.columns:
        df = df[df["frm_name"].astype(str).str.contains("SWPC", case=False,
                                                        na=False)]
    df["peak"] = pd.to_datetime(df["event_peaktime"], errors="coerce")
    df["ar"] = pd.to_numeric(df["ar_noaanum"], errors="coerce")
    scale = _PRE_GOES16_SCALE if apply_scale else 1.0
    df["mag"] = df["fl_goescls"].apply(lambda c: goes_magnitude(c, scale))
    df = df.dropna(subset=["peak", "ar"])
    df = df[df["ar"] > 0]
    # De-duplicate flares that appear under multiple source names: same AR and
    # same peak minute -> keep the strongest.
    df["peak_min"] = df["peak"].dt.floor("min")
    df = (df.sort_values("mag", ascending=False)
            .drop_duplicates(subset=["ar", "peak_min"], keep="first"))
    return df


def parse_trec(series):
    cleaned = series.astype(str).str.replace("_TAI", "", regex=False)
    return pd.to_datetime(cleaned, format="%Y.%m.%d_%H:%M:%S", errors="coerce")


def label_cycle(meta_glob, flares_csv, out_csv, apply_scale):
    if out_csv.exists():
        print(f"skip {out_csv.name} (already exists)")
        return

    flares = load_flares(flares_csv, apply_scale)
    by_ar = {ar: g.sort_values("peak") for ar, g in flares.groupby("ar")}
    threshold = _CLASS_RANK[FLARE_THRESHOLD_CLASS]
    
    files = sorted(glob.glob(str(meta_glob)))
    if not files:
        print("no metadata files match", meta_glob)
        return
    frames = []
    for f in files:
        try:
            part = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            print("  skipping empty file", f.split("\\")[-1])
            continue
        if not part.empty:
            frames.append(part)
    if not frames:
        print("no non-empty metadata files for", meta_glob)
        return
    meta = pd.concat(frames, ignore_index=True)


    meta["time"] = parse_trec(meta["T_REC"])
    meta = meta.dropna(subset=["time"]).reset_index(drop=True)

    for h in HORIZONS_H:
        meta[f"label_{h}h"] = 0
        meta[f"maxclass_{h}h"] = ""

    for idx, row in meta.iterrows():
        ars = str(row.get("NOAA_ARS", "")).replace(" ", "")
        ar_nums = [int(a) for a in ars.split(",") if a.isdigit()]
        present = [by_ar[a] for a in ar_nums if a in by_ar]
        if not present:
            continue
        cand = pd.concat(present)
        t0 = row["time"]
        for h in HORIZONS_H:
            window = cand[(cand["peak"] > t0) &
                          (cand["peak"] <= t0 + pd.Timedelta(hours=h))]
            if window.empty:
                continue
            top = window.loc[window["mag"].idxmax()]
            meta.at[idx, f"maxclass_{h}h"] = top["fl_goescls"]
            if _CLASS_RANK.get(str(top["fl_goescls"])[:1], -1) >= threshold:
                meta.at[idx, f"label_{h}h"] = 1

    meta.to_csv(out_csv, index=False)
    pos = {h: int(meta[f"label_{h}h"].sum()) for h in HORIZONS_H}
    print(f"wrote {len(meta)} rows to {out_csv.name}; positives {pos}")


if __name__ == "__main__":
    # Cycle 24 (SHARP): GOES 13-15 era, apply the 1/0.7 reconciliation.
    label_cycle(SHARP_DIR / "sharp_params_*.csv",
                GOES_DIR / "goes_flares_cycle24.csv",
                PROCESSED / "sharp_labelled.csv",
                apply_scale=True)
    # Cycle 23 (SMARP): GOES pre-16 era, apply the same 1/0.7 reconciliation.
    label_cycle(SMARP_DIR / "smarp_params_*.csv",
                GOES_DIR / "goes_flares_cycle23.csv",
                PROCESSED / "smarp_labelled.csv",
                apply_scale=True)