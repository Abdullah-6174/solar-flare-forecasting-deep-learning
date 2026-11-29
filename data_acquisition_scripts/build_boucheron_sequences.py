"""Build flare-aware 16-frame, 96-minute sequences from the labelled
Boucheron (Cycle 24) images, matching the scheme used for the other cycle,
and write a manifest. Images already exist locally, so no download is needed.

Scheme (Grim and Gradvohl, 2024): 16 frames at 96-min cadence, non-overlapping.
Flare-aware: keep all flaring sequences + NONFLARE_KEEP_FRACTION of quiet ones.
"""
import pandas as pd
from config import PROCESSED, CADENCE_MIN, HORIZONS_H

# ---- sequence scheme ----
FRAMES_PER_SEQUENCE = 16
FRAME_SPACING_MIN = CADENCE_MIN          # 96 minutes
# ---- flare-aware sampling (match the other cycle) ----
NONFLARE_KEEP_FRACTION = 0.25
RANDOM_SEED = 42
# --------------------------------------------------------


def load_labelled():
    path = PROCESSED / "boucheron_labelled.csv"
    if not path.exists():
        raise SystemExit("processed/boucheron_labelled.csv not found; "
                         "run relabel_boucheron.py first")
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])
    return df.sort_values(["NOAA_AR", "time"]).reset_index(drop=True)


def build_sequences(df):
    """Return a list of (NOAA_AR, [relpath,...], is_flaring). Frames are
    sampled at 96-min spacing from the dense native cadence."""
    label_cols = [f"label_{h}h" for h in HORIZONS_H
                  if f"label_{h}h" in df.columns]
    step = pd.Timedelta(minutes=FRAME_SPACING_MIN)
    tol = pd.Timedelta(minutes=FRAME_SPACING_MIN / 2)
    sequences = []

    for ar, g in df.groupby("NOAA_AR"):
        g = g.sort_values("time").reset_index(drop=True)
        times = g["time"].to_list()
        paths = g["relpath"].to_list()
        labels = (g[label_cols].max(axis=1).to_list()
                  if label_cols else [0] * len(g))
        i = 0
        while i < len(times):
            seq_paths, seq_flare = [], False
            t = times[i]
            for _ in range(FRAMES_PER_SEQUENCE):
                nearest = min(range(len(times)),
                              key=lambda k: abs(times[k] - t))
                if abs(times[nearest] - t) <= tol:
                    seq_paths.append(paths[nearest])
                    if labels[nearest] > 0:
                        seq_flare = True
                t = t + step
            if len(seq_paths) == FRAMES_PER_SEQUENCE:
                sequences.append((ar, seq_paths, seq_flare))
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
    # look up each frame's label by its relpath
    lookup = (df.set_index("relpath")[label_cols].to_dict("index")
              if label_cols else {})
    rows = []
    for seq_id, (ar, paths, is_flaring) in enumerate(sequences):
        entry = {"sequence_id": seq_id, "NOAA_AR": ar,
                 "n_frames": len(paths), "frames": ";".join(paths),
                 "is_flaring": int(is_flaring)}
        for h in HORIZONS_H:
            col = f"label_{h}h"
            if col in label_cols:
                vals = [lookup.get(p, {}).get(col, 0) for p in paths]
                entry[col] = int(max(vals)) if vals else 0
        rows.append(entry)
    out = PROCESSED / "boucheron_sequences_manifest.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote manifest with {len(rows):,} sequences to {out.name}")


if __name__ == "__main__":
    df = load_labelled()
    seqs = build_sequences(df)
    flaring, quiet, kept = select_sequences(seqs)
    print(f"active regions: {df['NOAA_AR'].nunique():,}")
    print(f"total sequences: {len(seqs):,}")
    print(f"  flaring sequences: {len(flaring):,}")
    print(f"  non-flaring sequences kept: {len(quiet):,}")
    print(f"NONFLARE_KEEP_FRACTION = {NONFLARE_KEEP_FRACTION}")
    print(f"sequences kept: {len(kept):,}")
    save_manifest(kept, df)