"""Fetch the GOES solar flare event list for both cycles from the HEK,
a single consistent catalogue source. Small and quick."""
import pandas as pd
from sunpy.net import Fido, attrs as a
from config import GOES_DIR

GOES_DIR.mkdir(parents=True, exist_ok=True)


def fetch(start, end, out_name):
    print(f"querying HEK flares {start} to {end} ...")
    result = Fido.search(
        a.Time(start, end),
        a.hek.EventType("FL"),
        a.hek.FL.GOESCls >= "C1.0",        # C and above; M threshold later
        a.hek.OBS.Observatory == "GOES",
    )
    hek = result["hek"]
    cols = ["event_starttime", "event_peaktime", "event_endtime",
            "fl_goescls", "ar_noaanum", "frm_name"]
    have = [c for c in cols if c in hek.colnames]
    df = pd.DataFrame({c: list(hek[c]) for c in have})
    out = GOES_DIR / out_name
    df.to_csv(out, index=False)
    print(f"  wrote {len(df)} flares to {out.name}")
    if "frm_name" in df.columns:
        print("  catalogue sources present:",
              ", ".join(sorted(df["frm_name"].dropna().unique())[:6]))


if __name__ == "__main__":
    fetch("1996-05-01", "2010-10-31", "goes_flares_cycle23.csv")
    fetch("2010-05-01", "2020-12-31", "goes_flares_cycle24.csv")