"""Build flare-aware 16-frame, 96-minute SMARP (Cycle 23) sequences from the
labelled parameters, matching the Boucheron scheme, then download only the
images those sequences require, in per-region batches, resumably.

Images inherit labels from the parameter rows (same region + T_REC), so no
separate image-labelling step is needed."""
import time
import pandas as pd
import drms
from config import (SMARP_SERIES, SMARP_DIR, PROCESSED, CADENCE_MIN,
                    JSOC_EMAIL, HORIZONS_H)

# ---- sequence scheme (identical to Boucheron / Grim and Gradvohl 2024) ----
FRAMES_PER_SEQUENCE = 16
FRAME_SPACING_MIN = CADENCE_MIN          # 96 minutes
NONFLARE_KEEP_FRACTION = 0.25
RANDOM_SEED = 42
# ---------------------------------------------------------------------------

client = drms.Client(email=JSOC_EMAIL)
img_dir = SMARP_DIR / "images"
img_dir.mkdir(parents=True, exist_ok=True)


def load_labelled():
    path = PROCESSED / "smarp_labelled.csv"
    if not path.exists():
        raise SystemExit("processed/smarp_labelled.csv not found; "
                         "run build_labels.py first")
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(
        df["T_REC"].astype(str).str.replace("_TAI", "", regex=False),
        format="%Y.%m.%d_%H:%M:%S", errors="coerce")
    df = df.dropna(subset=["time"])
    if "QUALITY" in df.columns:
        df = df[df["QUALITY"] == 0]
    return df.sort_values(["TARPNUM", "time"]).reset_index(drop=True)


def build_sequences(df):
    """Return (TARPNUM, [T_REC,...], is_flaring) sequences."""
    label_cols = [f"label_{h}h" for h in HORIZONS_H
                  if f"label_{h}h" in df.columns]
    step = pd.Timedelta(minutes=FRAME_SPACING_MIN)
    tol = pd.Timedelta(minutes=FRAME_SPACING_MIN / 2)
    sequences = []
    for tarp, g in df.groupby("TARPNUM"):
        g = g.sort_values("time").reset_index(drop=True)
        times = g["time"].to_list()
        recs = g["T_REC"].to_list()
        labels = (g[label_cols].max(axis=1).to_list()
                  if label_cols else [0] * len(g))
        i = 0
        while i < len(times):
            seq_recs, seq_flare = [], False
            t = times[i]
            for _ in range(FRAMES_PER_SEQUENCE):
                nearest = min(range(len(times)),
                              key=lambda k: abs(times[k] - t))
                if abs(times[nearest] - t) <= tol:
                    seq_recs.append(recs[nearest])
                    if labels[nearest] > 0:
                        seq_flare = True
                t = t + step
            if len(seq_recs) == FRAMES_PER_SEQUENCE:
                sequences.append((tarp, seq_recs, seq_flare))
            i += FRAMES_PER_SEQUENCE          # non-overlapping
    return sequences


def select_sequences(sequences):
    flaring = [s for s in sequences if s[2]]
    quiet = [s for s in sequences if not s[2]]
    if NONFLARE_KEEP_FRACTION < 1.0 and quiet:
        keep_n = int(len(quiet) * NONFLARE_KEEP_FRACTION)
        idx = (pd.Series(range(len(quiet)))
               .sample(n=keep_n, random_state=RANDOM_SEED).to_list())
        quiet = [quiet[k] for k in sorted(idx)]
    return flaring, quiet, flaring + quiet


def save_manifest(sequences, df):
    label_cols = [f"label_{h}h" for h in HORIZONS_H
                  if f"label_{h}h" in df.columns]
    lookup = (df.set_index(["TARPNUM", "T_REC"])[label_cols].to_dict("index")
              if label_cols else {})
    rows = []
    for seq_id, (tarp, recs, is_flaring) in enumerate(sequences):
        entry = {"sequence_id": seq_id, "TARPNUM": tarp,
                 "n_frames": len(recs), "frames": ";".join(recs),
                 "is_flaring": int(is_flaring)}
        for h in HORIZONS_H:
            col = f"label_{h}h"
            if col in label_cols:
                vals = [lookup.get((tarp, r), {}).get(col, 0) for r in recs]
                entry[col] = int(max(vals)) if vals else 0
        rows.append(entry)
    out = PROCESSED / "smarp_sequences_manifest.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote manifest with {len(rows):,} sequences to {out.name}")


def frames_from(sequences):
    by_region = {}
    for tarp, recs, _ in sequences:
        by_region.setdefault(tarp, set()).update(recs)
    return by_region


def download_images(by_region):
    total = len(by_region)
    MAX_WAIT_SECONDS = 900
    for n, (tarp, recs) in enumerate(sorted(by_region.items()), start=1):
        marker = img_dir / f".done_region_{tarp}"
        if marker.exists():
            print(f"[{n}/{total}] skip region {tarp} (done)")
            continue
        rec_list = ",".join(sorted(recs))
        query = f"{SMARP_SERIES}[{tarp}][{rec_list}]{{magnetogram}}"
        print(f"[{n}/{total}] exporting region {tarp} ({len(recs)} frames)")
        try:
            req = client.export(query, method="url", protocol="fits")
        except Exception as exc:                   # noqa: BLE001
            print(f"  submit failed -> {exc} (retry on rerun)")
            time.sleep(10)
            continue
        start = time.time()
        ok = False
        while time.time() - start < MAX_WAIT_SECONDS:
            try:
                req.wait(timeout=30)
            except Exception:                      # noqa: BLE001
                pass
            if getattr(req, "status", None) == 0:
                ok = True
                break
            time.sleep(5)
        if not ok:
            print(f"  region {tarp} timed out, skipping (retry on rerun)")
            continue
        try:
            req.download(str(img_dir))
            marker.touch()
            print(f"  region {tarp} done")
        except Exception as exc:                   # noqa: BLE001
            print(f"  download failed -> {exc} (retry on rerun)")
        time.sleep(5)


if __name__ == "__main__":
    df = load_labelled()
    seqs = build_sequences(df)
    flaring, quiet, kept = select_sequences(seqs)
    save_manifest(kept, df)
    by_region = frames_from(kept)
    n_frames = sum(len(v) for v in by_region.values())
    print(f"regions: {df['TARPNUM'].nunique():,}")
    print(f"total sequences: {len(seqs):,}")
    print(f"  flaring: {len(flaring):,}   quiet kept: {len(quiet):,}")
    print(f"sequences kept: {len(kept):,}")
    print(f"regions to fetch: {len(by_region):,}")
    print(f"frames to download: {n_frames:,}")
    download_images(by_region)   # uncomment AFTER reviewing the counts