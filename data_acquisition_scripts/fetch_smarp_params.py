"""Fetch SMARP (Cycle 23) scalar parameter metadata from JSOC, month by
month, resumably. Parameters only. Confirming keyword spellings first, since
SMARP comes from MDI and its names are not yet verified."""
import time
import pandas as pd
import drms
from config import (SMARP_SERIES, SMARP_START, SMARP_END, CADENCE_MIN,
                    SMARP_ID_KEYS, SMARP_PARAMS, SMARP_DIR, JSOC_EMAIL)

client = drms.Client(email=JSOC_EMAIL)
SMARP_DIR.mkdir(parents=True, exist_ok=True)


def list_available_keys():
    """Print the series keywords and check the config names against them.
    Run this FIRST for SMARP; its keyword spellings are unverified."""
    keys = client.keys(SMARP_SERIES)
    print(f"{len(keys)} keywords in {SMARP_SERIES}")
    for k in SMARP_ID_KEYS + SMARP_PARAMS:
        print(f"  {k:12s} ->", "FOUND" if k in keys else "*** NOT FOUND ***")


def month_windows(start_tai, end_tai):
    cur = pd.Timestamp(f"{start_tai[:4]}-{start_tai[5:7]}-01")
    end = pd.Timestamp(f"{end_tai[:4]}-{end_tai[5:7]}-01")
    while cur <= end:
        nxt = cur + pd.offsets.MonthBegin(1)
        s = cur.strftime("%Y.%m.%d_TAI")
        e = (nxt - pd.Timedelta(days=1)).strftime("%Y.%m.%d_TAI")
        yield s, e
        cur = nxt


def fetch_metadata(cycle_start=SMARP_START, cycle_end=SMARP_END):
    keys = SMARP_ID_KEYS + SMARP_PARAMS
    for s, e in month_windows(cycle_start, cycle_end):
        out = SMARP_DIR / f"smarp_params_{s[:7].replace('.', '_')}.csv"
        if out.exists():
            print("skip", out.name)
            continue
        query = f"{SMARP_SERIES}[][{s}-{e}@{CADENCE_MIN}m]"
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
    # Run ONE at a time.
    #list_available_keys()
    fetch_metadata()