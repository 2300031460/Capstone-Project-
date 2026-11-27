"""Stage 1: download StatsBomb open data and write the raw shot tables.

Usage:  python scripts/01_ingest.py
Output: data/raw/shots_{big4,intl,womens}.parquet
"""
import sys
import time
from pathlib import Path

# Player names contain non-ASCII characters; Windows consoles default to cp1252.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xglab import config as C
from xglab import ingest

GROUPS = [
    ("big4", C.BIG4_2015_16),
    ("intl", C.INTERNATIONAL),
    ("womens", C.WOMENS),
]


def main() -> None:
    t0 = time.time()
    for group, comps in GROUPS:
        out = C.RAW / f"shots_{group}.parquet"
        if out.exists():
            print(f"[{group}] already present, skipping ({out})")
            continue
        print(f"\n[{group}] {len(comps)} competitions")
        df = ingest.build_dataset(comps, group=group, workers=12)
        df.to_parquet(out, index=False)
        print(f"[{group}] wrote {len(df):,} shots -> {out}")
    print(f"\ntotal elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
