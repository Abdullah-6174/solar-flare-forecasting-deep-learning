"""Fill within-sequence parameter gaps in the enriched Boucheron manifest.

For each sequence, any frame whose parameters are missing inherits them from
the nearest frame in the same sequence that has them (forward then backward
fill). A sequence with NO parameters at all is dropped. Cycle 23 is already
100% matched, so it only needs a pass-through consistency check."""
import pandas as pd
import numpy as np
from config import PROCESSED

N_PARAMS = 4          # USFLUXL, MEANGBL, R_VALUE, AREA(_ACR)


def parse_param_series(cell):
    """'v,v,v,v;v,v,v,v;...' -> list of lists, '' -> [nan,nan,nan,nan]."""
    frames = []
    for token in str(cell).split(";"):
        parts = token.split(",")
        vals = []
        for p in parts:
            p = p.strip()
            vals.append(float(p) if p not in ("", "nan") else np.nan)
        # pad/truncate to N_PARAMS defensively
        vals = (vals + [np.nan] * N_PARAMS)[:N_PARAMS]
        frames.append(vals)
    return frames


def fill_sequence(frames):
    """Forward then backward fill missing frames within the sequence. Returns
    (filled_frames, n_filled) or (None, n) if the whole sequence is empty."""
    arr = np.array(frames, dtype=float)          # (n_frames, N_PARAMS)
    valid = ~np.isnan(arr).any(axis=1)           # which frames have all params
    if valid.sum() == 0:
        return None, 0                            # nothing to fill from
    n_missing = int((~valid).sum())
    # forward fill
    last = None
    for i in range(len(arr)):
        if valid[i]:
            last = arr[i].copy()
        elif last is not None:
            arr[i] = last
    # backward fill any leading gaps
    nxt = None
    for i in range(len(arr) - 1, -1, -1):
        if not np.isnan(arr[i]).any():
            nxt = arr[i].copy()
        elif nxt is not None:
            arr[i] = nxt
    return arr, n_missing


def serialize(arr):
    return ";".join(",".join(f"{v:.6g}" for v in row) for row in arr)


def process(manifest_name, out_name):
    df = pd.read_csv(PROCESSED / manifest_name)
    kept_rows, dropped, total_filled = [], 0, 0
    for _, row in df.iterrows():
        frames = parse_param_series(row["param_series"])
        filled, n_missing = fill_sequence(frames)
        if filled is None:
            dropped += 1
            continue
        total_filled += n_missing
        new_row = row.copy()
        new_row["param_series"] = serialize(filled)
        kept_rows.append(new_row)
    out = pd.DataFrame(kept_rows)
    # renumber sequence_id contiguously
    if "sequence_id" in out.columns:
        out["sequence_id"] = range(len(out))
    out.to_csv(PROCESSED / out_name, index=False)
    print(f"{manifest_name}: kept {len(out):,} sequences "
          f"(dropped {dropped} with no params); "
          f"filled {total_filled:,} missing frames -> {out_name}")


if __name__ == "__main__":
    process("boucheron_manifest_enriched.csv",
            "boucheron_manifest_final.csv")
    process("smarp_manifest_enriched.csv",
            "smarp_manifest_final.csv")