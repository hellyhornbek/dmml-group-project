"""
user_genre.py - the user x genre tables.

Two tables, both in long format:

    user_genre  one row per (year, user_id, genre): bucket, listens and share
                bucket = the user's bucket (0-99), so one file for several bucket ranges can be split again
                (for example development users 0-9 and validation users 10-19 from one file made with SPLIT = range(0, 20))
                share = the user's listens in this genre / the user's labelled listens that year
                (the shares of one user-year add up to 1)
                With genre_family = True there is one more column, genre_family: the family of the genre
                (see genre_taxonomy.py). Summing the shares per family gives the user's share in each family.
    user_year   one row per (year, user_id): total_listens, labelled_listens, coverage_pct, bucket
                labelled = the listens that have a genre, coverage_pct = labelled / total in percent

Settings: years and split, and genre_family (True = add the column genre_family).
Everything else is fixed: duplicate listens (is_dup) are dropped, and genre is looked up the same way as in
listens_slice.py (the steps are reused from there).
Listens without a genre count in total_listens, but get no row in user_genre.

Use from the notebook:

    from Scripts.user_genre import run

    run(years=YEARS, split=SPLIT, genre_family=genre_family,
        extract_path=EXTRACT_PATH, mb_path=MB_PATH, mbcan_path=MBCAN_PATH,
        genre_tax_path=GENRE_TAX_PATH, output=OUTPUT, memory_limit=MEMORY_LIMIT)

Output file names: user_genre_bucket_<first>_<last>_<year(s)>.csv and user_year_bucket_<first>_<last>_<year(s)>.csv
(.parquet instead of, or next to, .csv with parquet = True; csv = True is the default)
Order of the steps:
    1. check the settings   2. select listens   3. drop duplicates   4. link genre (MusicBrainz)
    5. build the tables     6. save
"""

import os, shutil, tempfile, time
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from .listens_slice import (check_settings, select_listens, remove_duplicates, link_musicbrainz,
                            add_genre_family, run_sql, scalar)


def build_tables(con, users, with_family=False):
    """From the table `listens` (needs user_id, year, genre, and genre_family if with_family) build `user_year` and
    `user_genre`, and check them. With with_family user_genre gets the column genre_family."""
    print("[5/6] Building the user tables" + (" (with the column genre_family)" if with_family else ""))
    family = "genre_family, " if with_family else ""                    # one genre has one family, so grouping by both keeps one row per genre
    con.register("users_bucket", users[["user_id", "bucket"]])

    # one row per user-year: all listens, and the listens that have a genre
    run_sql(con, """
        CREATE OR REPLACE TABLE user_year AS
        SELECT l.year, l.user_id,
               count(*)                                              AS total_listens,
               count(l.genre)                                        AS labelled_listens,
               round(100.0 * count(l.genre) / count(*), 1)           AS coverage_pct,
               any_value(u.bucket)                                   AS bucket
        FROM listens l JOIN users_bucket u USING (user_id)
        GROUP BY l.year, l.user_id
    """)

    # one row per user-year-genre; share = listens in the genre / the user's labelled listens
    run_sql(con, f"""
        CREATE OR REPLACE TABLE user_genre AS
        SELECT g.year, g.user_id, y.bucket, g.genre, {family}g.listens, g.listens * 1.0 / y.labelled_listens AS share
        FROM (SELECT year, user_id, genre, {family}count(*) AS listens
              FROM listens WHERE genre IS NOT NULL GROUP BY year, user_id, genre{', genre_family' if with_family else ''}) g
        JOIN user_year y USING (year, user_id)
        ORDER BY year, user_id, share DESC, genre
    """)

    # CHECK 1: the totals add up to the listens we have
    n_listens = scalar(con, "SELECT count(*) FROM listens")
    assert scalar(con, "SELECT sum(total_listens) FROM user_year") == n_listens, "total_listens differ from the listens"
    # CHECK 2: the genre rows add up to the labelled listens
    n_labelled = scalar(con, "SELECT sum(labelled_listens) FROM user_year")
    assert scalar(con, "SELECT sum(listens) FROM user_genre") == n_labelled, "genre rows differ from labelled listens"
    # CHECK 3: the shares of every user-year add up to 1
    bad = scalar(con, "SELECT count(*) FROM (SELECT year, user_id FROM user_genre GROUP BY year, user_id HAVING abs(sum(share) - 1) > 1e-9)")
    assert bad == 0, f"shares do not add up to 1 for {bad} user-years"

    n_user_years = scalar(con, "SELECT count(*) FROM user_year")
    n_rows = scalar(con, "SELECT count(*) FROM user_genre")
    n_genres = scalar(con, "SELECT count(DISTINCT genre) FROM user_genre")
    median_cov = scalar(con, "SELECT median(coverage_pct) FROM user_year")
    print(f"      {n_user_years:,} user-years, {n_rows:,} rows (year, user, genre), {n_genres:,} different genres")
    if with_family:
        n_families = scalar(con, "SELECT count(DISTINCT genre_family) FROM user_genre")
        print(f"      genre_family: {n_families:,} different families")
    print(f"      median coverage: {median_cov}% of a user's listens have a genre")
    print("      checks: totals, genre rows and shares add up")
    return {"listens": n_listens, "labelled_listens": n_labelled, "user_years": n_user_years,
            "user_genre_rows": n_rows, "genres": n_genres, "median_coverage_pct": median_cov}


def save_tables(con, output, years, buckets, settings, log, parquet=False, csv=True):
    """Save both tables as csv and/or parquet. File names are built from the settings. A settings log goes next to the files."""
    print(f"[6/6] Saving to {output}")
    Path(output).mkdir(parents=True, exist_ok=True)
    span = f"{years[0]}" if len(years) == 1 else f"{years[0]}_{years[-1]}"
    part = f"bucket_{min(buckets):02d}_{max(buckets):02d}_{span}"
    genre_name = "user_genre"
    formats = [("parquet", "(FORMAT parquet)")] * parquet + [("csv", "(FORMAT csv, HEADER)")] * csv
    for table, name in [("user_genre", genre_name), ("user_year", "user_year")]:
        for ext, options in formats:
            run_sql(con, f"COPY (SELECT * FROM {table}) TO '{Path(output) / f'{name}_{part}.{ext}'}' {options}")
            print(f"      {name}_{part}.{ext}")

    lines = [f"{genre_name} and user_year, {part}", f"made: {datetime.now():%Y-%m-%d %H:%M}", ""]
    lines += [f"{key}: {value}" for key, value in settings.items()]
    lines += ["", "what happened:"] + [f"{key}: {value}" for key, value in log.items()]
    (Path(output) / f"{genre_name}_{part}_settings.txt").write_text("\n".join(lines) + "\n")
    print(f"      {genre_name}_{part}_settings.txt")


def run(years, split, extract_path, mb_path, mbcan_path, genre_tax_path, output, genre_family=False,
        parquet=False, csv=True, memory_limit="4GB"):
    """Run all the steps in order."""
    assert parquet or csv, "nothing would be saved: set parquet = True, csv = True, or both"
    print("=" * 60)
    started = time.time()
    features = {"year": True, "user_id": True, "genre": True}           # what this table needs, fixed
    paths = {"EXTRACT_PATH": extract_path, "MB_PATH": mb_path, "MBCAN_PATH": mbcan_path, "GENRE_TAX_PATH": genre_tax_path}
    years, buckets, chosen = check_settings(years, split, features, True, [], paths)

    work = tempfile.mkdtemp(prefix="user_genre_")                        # work files, removed at the end
    con = duckdb.connect(os.path.join(work, "work.duckdb"))
    run_sql(con, f"PRAGMA memory_limit='{memory_limit}'")
    run_sql(con, f"PRAGMA temp_directory='{os.path.join(work, 'spill')}'")
    users = pd.read_csv(Path(extract_path) / "cohort_users.csv")
    log = {}
    settings = {"years": f"{years[0]}-{years[-1]}", "buckets": f"{min(buckets)}-{max(buckets)}",
                "genre_family": genre_family, "drop_duplicates": True,
                "missing genre": "kept in total_listens, no row in user_genre"}
    try:
        select_listens(con, extract_path, years, buckets, log)
        remove_duplicates(con, True, log)
        link_musicbrainz(con, features, mb_path, mbcan_path, genre_tax_path, log)
        if genre_family:
            add_genre_family(con, genre_tax_path, log, mb_path)
        log.update(build_tables(con, users, with_family=genre_family))
        save_tables(con, output, years, buckets, settings, log, parquet=parquet, csv=csv)
    finally:
        con.close()
        shutil.rmtree(work, ignore_errors=True)
    print(f"done ({time.time() - started:.0f} s)")
