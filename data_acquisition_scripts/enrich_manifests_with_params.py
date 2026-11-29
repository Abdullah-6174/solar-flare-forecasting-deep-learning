"""Join the four common scalar parameters onto each frame of each sequence,
producing enriched manifests. Cycle 23 (SMARP) joins exactly by region+T_REC
since images and params share timestamps. Cycle 24 (Boucheron) joins each
image timestamp to the NEAREST SHARP param row for that region within a
tolerance, since the two datasets were sampled independently."""
import re
import pandas as pd
import numpy as np
from config import PROCESSED

PARAMS = ["USFLUXL", "MEANGBL", "R_VALUE", "AREA_ACR"]
SMARP_PARAMS = ["USFLUXL", "MEANGBL", "R_VALUE", "AREA"]
TOLERANCE = pd.Timedelta(hours=2)      # nearest-match window for Boucheron


def ts_from_boucheron(relpath):
    m = re.search(r"\.(\d{8}_\d{6})_TAI", relpath)
    return pd.to_datetime(m.group(1), format="%Y%m%d_%H%M%S") if m else None


def parse_trec(s):
    # Try the existing behaviour, but the caller now prefers the pre-computed
    # 'time' column when present.
    cleaned = s.astype(str).str.replace("_TAI", "", regex=False)
    return pd.to_datetime(cleaned, format="mixed", errors="coerce")


# ---------------- Cycle 24: Boucheron -> SHARP params ----------------
def enrich_boucheron():
    man = pd.read_csv(PROCESSED / "boucheron_sequences_manifest.csv")
    lab = pd.read_csv(PROCESSED / "sharp_labelled.csv")
    # Prefer the pre-computed 'time' column if it exists and parses; else
    # parse T_REC. This avoids re-parsing a format that round-tripped oddly.
    if "time" in lab.columns:
        lab["time"] = pd.to_datetime(lab["time"], errors="coerce")
    if "time" not in lab.columns or lab["time"].isna().all():
        lab["time"] = parse_trec(lab["T_REC"])
    lab = lab.dropna(subset=["time"])
    print(f"  parsed {lab['time'].notna().sum():,} valid timestamps "
          f"of {len(lab):,}")
    # Build an integer-region -> params table by expanding NOAA_ARS, which may
    # be "11064", "MISSING", or "11349,11351". Each real region maps to all
    # param rows where it appears.
    records = {}
    for _, r in lab.iterrows():
        raw = str(r.get("NOAA_ARS", ""))
        for tok in raw.replace(" ", "").split(","):
            if tok.isdigit():
                records.setdefault(int(tok), []).append(r)
    by_ar = {}
    for ar, rows in records.items():
        g = pd.DataFrame(rows)
        by_ar[ar] = g[["time"] + PARAMS].sort_values("time").reset_index(
            drop=True)

    matched = missing = 0
    param_series_all = []
    for _, row in man.iterrows():
        ar = int(row["NOAA_AR"])
        frames = str(row["frames"]).split(";")
        seq_params = []
        cand = by_ar.get(ar)
        for relpath in frames:
            t = ts_from_boucheron(relpath)
            vals = [np.nan] * len(PARAMS)
            if cand is not None and t is not None:
                diffs = (cand["time"] - t).abs()
                idx = diffs.idxmin()
                if diffs.loc[idx] <= TOLERANCE:
                    vals = [float(cand.loc[idx, p]) for p in PARAMS]
                    matched += 1
                else:
                    missing += 1
            else:
                missing += 1
            seq_params.append(vals)
        param_series_all.append(
            ";".join(",".join("" if (isinstance(v, float) and np.isnan(v))
                              else f"{v:.6g}" for v in fp)
                     for fp in seq_params))
    man["param_series"] = param_series_all
    out = PROCESSED / "boucheron_manifest_enriched.csv"
    man.to_csv(out, index=False)
    total = matched + missing
    print(f"Cycle 24: {matched:,}/{total:,} frames matched to params "
          f"({100*matched/total:.1f}%), {missing:,} missing -> {out.name}")


# ---------------- Cycle 23: SMARP exact join ----------------
def enrich_smarp():
    man = pd.read_csv(PROCESSED / "smarp_sequences_manifest.csv")
    lab = pd.read_csv(PROCESSED / "smarp_labelled.csv")
    # exact key: (TARPNUM, T_REC)
    key_cols = ["TARPNUM", "T_REC"]
    lab_idx = lab.set_index(key_cols)
    have = [p for p in SMARP_PARAMS if p in lab.columns]

    matched = missing = 0
    param_series_all = []
    for _, row in man.iterrows():
        tarp = int(row["TARPNUM"])
        frames = str(row["frames"]).split(";")
        seq_params = []
        for trec in frames:
            vals = [np.nan] * len(have)
            try:
                r = lab_idx.loc[(tarp, trec)]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                vals = [float(r[p]) for p in have]
                matched += 1
            except KeyError:
                missing += 1
            seq_params.append(vals)
        param_series_all.append(
            ";".join(",".join("" if (isinstance(v, float) and np.isnan(v))
                              else f"{v:.6g}" for v in fp)
                     for fp in seq_params))
    man["param_series"] = param_series_all
    out = PROCESSED / "smarp_manifest_enriched.csv"
    man.to_csv(out, index=False)
    total = matched + missing
    print(f"Cycle 23: {matched:,}/{total:,} frames matched to params "
          f"({100*matched/total:.1f}%), {missing:,} missing -> {out.name}")


if __name__ == "__main__":
    enrich_boucheron()
    enrich_smarp()