"""Spread (entropy) tables from the full ListenBrainz extract, same measures as death-of-fandom.ipynb.

Reads Extract/extract/year=<YEAR>/part-*.parquet directly with DuckDB (no need to load into pandas)
and writes, into this folder:
  extract_<YEAR>_user_artist_spread.csv   per user: how evenly their listens spread over artists
  extract_<YEAR>_user_album_spread.csv    per user: how evenly their listens spread over albums
  extract_<YEAR>_artist_user_spread.csv   per artist: how evenly its listens spread over users

Usage (from any folder):
  python extract_spread.py 2023          # one year
  python extract_spread.py 2019 2023     # a range of years, inclusive (pooled together)
  python extract_spread.py all           # every year

Cleaning, as in the notebook / test sample:
  - exact repeats (is_dup) are dropped
  - artist and album names are lowercased and stripped; empty names count as missing and are left out
  - an album is identified by (artist, album name), so "greatest hits" by two artists are two albums

Measures per group (same columns as the notebook's CSVs, plus listens):
  n_<items>       number of distinct items
  top_<item>_pct  share of the group's listens on its most-played item (%)
  entropy         Shannon entropy in bits, H = -sum p log2 p
  entropy_norm    H / log2(n_items), 0 = one item only (set to 0 when n_items = 1), 1 = perfectly even
"""
import sys
import time
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
EXTRACT = HERE.parent / "Extract" / "extract"


def year_glob(args):
    if not args or args[0] == "all":
        return [str(EXTRACT / "year=*" / "part-*.parquet")], "all"
    lo = int(args[0])
    hi = int(args[1]) if len(args) > 1 else lo
    files = [str(EXTRACT / f"year={y}" / "part-*.parquet") for y in range(lo, hi + 1)
             if (EXTRACT / f"year={y}").is_dir()]
    if not files:
        sys.exit(f"No year folders found for {lo}-{hi} in {EXTRACT}")
    return files, str(lo) if lo == hi else f"{lo}-{hi}"


def spread_sql(group, item, item_label):
    """Entropy of `group`'s listens over `item`, computed from per-(group, item) counts in table `counts`.

    Uses H = log2(N) - sum(c * log2 c) / N, which equals -sum p log2 p with p = c / N.
    """
    return f"""
        select {group},
               sum(c)::bigint                                        as listens,
               count(*)                                              as n_{item_label}s,
               100.0 * max(c) / sum(c)                               as top_{item_label}_pct,
               log2(sum(c)) - sum(c * log2(c)) / sum(c)              as entropy,
               case when count(*) > 1
                    then (log2(sum(c)) - sum(c * log2(c)) / sum(c)) / log2(count(*))
                    else 0 end                                       as entropy_norm
        from (select {group}, {item}, count(*)::double as c
              from listens where {item} is not null
              group by all)
        group by {group}
        order by {group}
    """


def main():
    files, tag = year_glob(sys.argv[1:])
    t0 = time.time()
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='6GB'")
    con.execute(f"PRAGMA temp_directory='{(HERE / '.duckdb_tmp').as_posix()}'")

    # Clean view over the parquet files: only the three columns we need are ever read from disk
    file_list = ", ".join(f"'{Path(f).as_posix()}'" for f in files)
    con.execute(f"""
        create view listens as
        select user_id,
               nullif(lower(trim(artist_name)), '')  as artist,
               case when nullif(lower(trim(release_name)), '') is not null
                         and nullif(lower(trim(artist_name)), '') is not null
                    then lower(trim(artist_name)) || ' || ' || lower(trim(release_name)) end as album
        from read_parquet([{file_list}], hive_partitioning = false)
        where not coalesce(is_dup, false)
    """)

    jobs = [
        (f"extract_{tag}_user_artist_spread.csv", spread_sql("user_id", "artist", "artist")),
        (f"extract_{tag}_user_album_spread.csv", spread_sql("user_id", "album", "album")),
        (f"extract_{tag}_artist_user_spread.csv", spread_sql("artist", "user_id", "user")),
    ]
    for name, sql in jobs:
        out = (HERE / name).as_posix()
        con.execute(f"copy ({sql}) to '{out}' (header, delimiter ',')")
        n = con.execute(f"select count(*) from read_csv('{out}')").fetchone()[0]
        print(f"[{time.time() - t0:6.0f}s] {name}: {n:,} rows", flush=True)


if __name__ == "__main__":
    main()
