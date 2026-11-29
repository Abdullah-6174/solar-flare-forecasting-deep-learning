"""Fetch SHARP (Cycle 24) scalar parameter metadata from JSOC, month by
month, resumably. Parameters only, no images (images come from Boucheron)."""
import time
import pandas as pd
import drms
from config import (SHARP_SERIES, SHARP_START, SHARP_END, CADENCE_MIN,
                    SHARP_ID_KEYS, SHARP_PARAMS, SHARP_DIR, JSOC_EMAIL)

client = drms.Client(email=JSOC_EMAIL)
SHARP_DIR.mkdir(parents=True, exist_ok=True)


def list_available_keys():
    """Print the series keywords and check the config names against them."""
    keys = client.keys(SHARP_SERIES)
    print(f"{len(keys)} keywords in {SHARP_SERIES}")
    for k in SHARP_ID_KEYS + SHARP_PARAMS:
        print(f"  {k:12s} ->", "FOUND" if k in keys else "*** NOT FOUND ***")


def month_windows(start_tai, end_tai):
    """Yield (start, end) TAI strings one calendar month at a time."""
    cur = pd.Timestamp(f"{start_tai[:4]}-{start_tai[5:7]}-01")
    end = pd.Timestamp(f"{end_tai[:4]}-{end_tai[5:7]}-01")
    while cur <= end:
        nxt = cur + pd.offsets.MonthBegin(1)
        s = cur.strftime("%Y.%m.%d_TAI")
        e = (nxt - pd.Timedelta(days=1)).strftime("%Y.%m.%d_TAI")
        yield s, e
        cur = nxt


def fetch_metadata(cycle_start=SHARP_START, cycle_end=SHARP_END):
    keys = SHARP_ID_KEYS + SHARP_PARAMS
    for s, e in month_windows(cycle_start, cycle_end):
        out = SHARP_DIR / f"sharp_params_{s[:7].replace('.', '_')}.csv"
        if out.exists():
            print("skip", out.name)
            continue
        query = f"{SHARP_SERIES}[][{s}-{e}@{CADENCE_MIN}m]"
        print("querying", query)
        try:
            df = client.query(query, key=keys)
        except Exception as exc:                       # noqa: BLE001
            print("query failed, retrying once in 30s:", exc)
            time.sleep(30)
            df = client.query(query, key=keys)
        df.to_csv(out, index=False)
        print(f"  wrote {len(df)} rows to {out.name}")


if __name__ == "__main__":
    # Run ONE at a time by commenting/uncommenting.
    #list_available_keys()
    fetch_metadata()