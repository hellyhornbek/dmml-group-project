"""
user_artist.py - the user x artist table.

One row per (year, user_id, artist), in long format, like user_genre but for artists:

    artist_key  the artist name made comparable: lower case, no accents, "&amp;" read as "&", only letters and digits
                (so LINKIN PARK and Linkin Park are one artist). The key is the same in every slice.
    artist      the spelling of the artist that is played most (in this slice), for reading
    listens     the user's listens of this artist in this year
    share       listens / the user's listens that year that have an artist name (adds up to 1 per user-year)

Only years and split are settings. Duplicate listens (is_dup) are dropped. No MusicBrainz is needed here,
so the run is fast. Artists are not cut at "feat." or "&": "A feat. B" is its own artist. A listen with an
empty artist name is left out (there is practically none).

Use from the notebook:

    from Scripts.user_artist import run

    run(years=YEARS, split=SPLIT, extract_path=EXTRACT_PATH, output=OUTPUT, memory_limit=MEMORY_LIMIT)

Output file name: user_artist_bucket_<first>_<last>_<year(s)>.csv
(.parquet instead of, or next to, .csv with parquet = True; csv = True is the default)
Order of the steps:
    1. check the settings   2. select listens   3. drop duplicates   4. build the table   5. save
"""

import os, shutil, tempfile, time
from datetime import datetime
from pathlib import Path

import duckdb

from .listens_slice import check_settings, select_listens, remove_duplicates, key_sql, run_sql, scalar


def build_table(con):
    """From the table `listens` (needs user_id, year, artist_name) build `user_artist`, and check it."""
    print("[4/5] Building the user artist table")

    # the key: lower case, no accents, "&amp;" as "&", then only letters and digits (any alphabet), see key_sql.
    run_sql(con, f"""
        CREATE OR REPLACE TABLE named AS
        SELECT user_id, year, artist_name, {key_sql('artist_name')} AS artist_key
        FROM listens WHERE trim(artist_name) <> ''
    """)

    # the spelling shown for each key: the most played one (ties: alphabetical)
    run_sql(con, """
        CREATE OR REPLACE TABLE spelling AS
        SELECT artist_key, artist_name AS artist
        FROM (SELECT artist_key, artist_name, count(*) AS n FROM named GROUP BY artist_key, artist_name)
        QUALIFY row_number() OVER (PARTITION BY artist_key ORDER BY n DESC, artist_name) = 1
    """)

    run_sql(con, """
        CREATE OR REPLACE TABLE user_artist AS
        SELECT n.year, n.user_id, n.artist_key, s.artist, count(*) AS listens,
               count(*) * 1.0 / sum(count(*)) OVER (PARTITION BY n.year, n.user_id) AS share
        FROM named n JOIN spelling s USING (artist_key)
        GROUP BY n.year, n.user_id, n.artist_key, s.artist
        ORDER BY n.year, n.user_id, share DESC, n.artist_key
    """)

    # CHECK 1: the rows add up to the listens that have an artist name
    n_named = scalar(con, "SELECT count(*) FROM named")
    assert scalar(con, "SELECT sum(listens) FROM user_artist") == n_named, "listens differ from the listens with an artist"
    # CHECK 2: the shares of every user-year add up to 1
    bad = scalar(con, "SELECT count(*) FROM (SELECT year, user_id FROM user_artist GROUP BY year, user_id HAVING abs(sum(share) - 1) > 1e-9)")
    assert bad == 0, f"shares do not add up to 1 for {bad} user-years"
    # CHECK 3: one spelling per key
    assert scalar(con, "SELECT count(*) - count(DISTINCT artist_key) FROM spelling") == 0, "a key has two spellings"

    n_listens = scalar(con, "SELECT count(*) FROM listens")
    n_raw = scalar(con, "SELECT count(DISTINCT artist_name) FROM named")
    n_artists = scalar(con, "SELECT count(DISTINCT artist_key) FROM user_artist")
    n_rows = scalar(con, "SELECT count(*) FROM user_artist")
    n_users = scalar(con, "SELECT count(DISTINCT (year, user_id)) FROM user_artist")
    print(f"      {n_users:,} user-years, {n_rows:,} rows (year, user, artist)")
    print(f"      {n_raw:,} different artist names became {n_artists:,} artists ({n_raw - n_artists:,} spelling variants merged)")
    print(f"      {n_listens - n_named:,} listens without an artist name left out")
    print("      checks: rows and shares add up")
    return {"listens": n_listens, "listens_with_artist": n_named, "user_years": n_users, "user_artist_rows": n_rows,
            "artist_names_before": n_raw, "artists_after": n_artists}


def save_table(con, output, years, buckets, settings, log, parquet=False, csv=True):
    """Save the table as csv and/or parquet. The file name is built from the settings. A settings log goes next to it."""
    print(f"[5/5] Saving to {output}")
    Path(output).mkdir(parents=True, exist_ok=True)
    span = f"{years[0]}" if len(years) == 1 else f"{years[0]}_{years[-1]}"
    part = f"bucket_{min(buckets):02d}_{max(buckets):02d}_{span}"
    formats = [("parquet", "(FORMAT parquet)")] * parquet + [("csv", "(FORMAT csv, HEADER)")] * csv
    for ext, options in formats:
        run_sql(con, f"COPY (SELECT * FROM user_artist) TO '{Path(output) / f'user_artist_{part}.{ext}'}' {options}")
        print(f"      user_artist_{part}.{ext}")

    lines = [f"user_artist, {part}", f"made: {datetime.now():%Y-%m-%d %H:%M}", ""]
    lines += [f"{key}: {value}" for key, value in settings.items()]
    lines += ["", "what happened:"] + [f"{key}: {value}" for key, value in log.items()]
    (Path(output) / f"user_artist_{part}_settings.txt").write_text("\n".join(lines) + "\n")
    print(f"      user_artist_{part}_settings.txt")


def run(years, split, extract_path, output, parquet=False, csv=True, memory_limit="4GB"):
    """Run all the steps in order."""
    assert parquet or csv, "nothing would be saved: set parquet = True, csv = True, or both"
    print("=" * 60)
    started = time.time()
    features = {"year": True, "user_id": True, "artist_title": True}      # what this table needs, fixed
    years, buckets, chosen = check_settings(years, split, features, True, [], {"EXTRACT_PATH": extract_path})

    work = tempfile.mkdtemp(prefix="user_artist_")                        # work files, removed at the end
    con = duckdb.connect(os.path.join(work, "work.duckdb"))
    run_sql(con, f"PRAGMA memory_limit='{memory_limit}'")
    run_sql(con, f"PRAGMA temp_directory='{os.path.join(work, 'spill')}'")
    log = {}
    settings = {"years": f"{years[0]}-{years[-1]}", "buckets": f"{min(buckets)}-{max(buckets)}",
                "drop_duplicates": True, "artist": "cleaned name (lower case, no accents, letters and digits only)"}
    try:
        select_listens(con, extract_path, years, buckets, log)
        remove_duplicates(con, True, log)
        log.update(build_table(con))
        save_table(con, output, years, buckets, settings, log, parquet=parquet, csv=csv)
    finally:
        con.close()
        shutil.rmtree(work, ignore_errors=True)
    print(f"done ({time.time() - started:.0f} s)")
