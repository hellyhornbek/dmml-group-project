"""
sessions.py - the listening sessions table (for the sessions question).

One row per listen that belongs to a session. A session is a run of listens by one user where no gap between two
listens is longer than min_gap. The cleaning and the splitting follow Johan's work on the branch RQ3/sessions-2023
(src/clean_2a..2d and make_listening_sessions.py), but users and years come from our year / bucket settings, so
the sessions are made from the same users as the other tables.

Order of the steps:
    1. check the settings        2. select listens        3. drop duplicates (is_dup)      (Johan's 2A)
    4. drop missing names        (no artist or no track)                                   (Johan's 2B)
    5. drop case repeats         (same second, same artist + track apart from case)        (Johan's 2C)
    6. drop bulk clusters        (a second with more than max_same_second listens)         (Johan's 2D)
    7. link to MusicBrainz       (only if genre, genre_family or release_year is on), then standardize the names
    8. make the sessions         9. save

The sessions are made from ALL the chosen years together, per user. A session that runs over midnight on 31 December
therefore stays one session. The first listen of a session is position 1.

Names: artist, track and album names are standardized the same way as in user_artist (lower case, no accents,
"&amp;" read as "&", only letters and digits give the key). All spellings with the same key get ONE spelling, the one
that is played most in this run, so two listens are the same artist / track / album exactly when the texts are equal.
Tracks are standardized inside the artist, albums too ("Greatest Hits" of two artists are two albums).
Not merged: "feat." versions, "(Remastered)" and the like, because their keys differ.

Columns: user_id, year, ts (Unix seconds), listen_time_utc, track_title, artist_title, album_title, release_year,
genre, session_id, position_in_session (+ genre_family if switched on). release_year and genre need the MusicBrainz
link (slow). If they are switched off in features they are not in the file.

Differences from Johan's code (on purpose or because the extract has other columns):
    - the extract has no recording / artist ids in the work table, so in step 5 the copy that is kept is the one
      that has an album name (then the alphabetically first), where Johan keeps the one with an id
    - listens in the same second are put in the order: track, artist, album (his order was the order of the csv)
    - no MusicBrainz ids, Spotify id, isrc, duration or source columns
    - session_id counts from 0 over this run, so it changes if the users or years change. (user_id, session_id)
      should not be compared between runs

Use from the notebook:

    from Scripts.sessions import run

    run(years=YEARS, split=SPLIT, features={"genre": True, "genre_family": False, "release_year": True},
        drop_duplicates=True, drop_case_repeats=True, max_same_second=5,
        min_gap_minutes=30, min_len=5, max_len=25,
        extract_path=EXTRACT_PATH, mb_path=MB_PATH, mbcan_path=MBCAN_PATH, genre_tax_path=GENRE_TAX_PATH,
        output=OUTPUT, parquet=True, csv=False, memory_limit=MEMORY_LIMIT)

Output file name: session_listens_bucket_<first>_<last>_<year or first_last year>.parquet
(one row per listen in a session; the per-session table is made from it by RQ3's 01_session_features.ipynb)
"""

import os, shutil, tempfile, time
from datetime import datetime
from pathlib import Path

import duckdb

from .listens_slice import (check_settings, select_listens, remove_duplicates, link_musicbrainz, add_genre_family,
                            key_sql, run_sql, scalar)

# the order of listens inside one user. Listens in the same second are put in a fixed order, so a run is repeatable.
ORDER = "ts, track_name, artist_name, coalesce(release_name, '')"


# ============================================================
#  4. Drop missing names  (Johan's 2B)
# ============================================================

def remove_missing_names(con, log):
    """A session needs to know what was played. Listens with no artist name or no track name are dropped."""
    print("[4/9] Dropping listens with no artist or no track name")
    n_before = scalar(con, "SELECT count(*) FROM listens")
    run_sql(con, "DELETE FROM listens WHERE trim(artist_name) = '' OR trim(track_name) = ''")
    n_after = scalar(con, "SELECT count(*) FROM listens")
    print(f"      {n_before - n_after:,} listens dropped, {n_after:,} left")
    log["missing_names_dropped"] = n_before - n_after


# ============================================================
#  5. Drop case repeats  (Johan's 2C)
# ============================================================

def remove_case_repeats(con, drop_case_repeats, log):
    """Two listens of one user in the same second whose artist and track are equal after lower-casing are one listen."""
    print("[5/9] Dropping repeats that only differ in upper / lower case")
    if not drop_case_repeats:
        print("      skipped (drop_case_repeats = False)")
        log["case_repeats_dropped"] = 0
        return
    n_before = scalar(con, "SELECT count(*) FROM listens")
    run_sql(con, """
        CREATE OR REPLACE TABLE listens AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, row_number() OVER (
                PARTITION BY user_id, ts, lower(artist_name), lower(track_name)
                ORDER BY coalesce(trim(release_name), '') = '', release_name, artist_name, track_name) AS rn
            FROM listens)
        WHERE rn = 1
    """)
    n_after = scalar(con, "SELECT count(*) FROM listens")
    print(f"      {n_before - n_after:,} listens dropped, {n_after:,} left")
    log["case_repeats_dropped"] = n_before - n_after


# ============================================================
#  6. Drop bulk clusters  (Johan's 2D)
# ============================================================

def remove_bulk_clusters(con, max_same_second, log):
    """A second in which one user has more than max_same_second listens is a bulk import, not real listening.
    ALL listens of such a second are dropped (they would make a fake session with no gaps)."""
    print("[6/9] Dropping bulk clusters")
    if max_same_second is None:
        print("      skipped (max_same_second = None)")
        log["bulk_clusters_dropped"] = 0
        return
    n_before = scalar(con, "SELECT count(*) FROM listens")
    n_seconds = scalar(con, f"SELECT count(*) FROM (SELECT 1 FROM listens GROUP BY user_id, ts HAVING count(*) > {int(max_same_second)})")
    run_sql(con, f"""
        CREATE OR REPLACE TABLE listens AS
        SELECT * FROM listens ANTI JOIN (
            SELECT user_id, ts FROM listens GROUP BY user_id, ts HAVING count(*) > {int(max_same_second)}
        ) AS clusters USING (user_id, ts)
    """)
    n_after = scalar(con, "SELECT count(*) FROM listens")
    print(f"      {n_before - n_after:,} listens in {n_seconds:,} seconds with more than {max_same_second} listens dropped, "
          f"{n_after:,} left")
    log["bulk_clusters_dropped"] = n_before - n_after


# ============================================================
#  7b. Standardize the names
# ============================================================

def standardize_names(con, log):
    """Give every artist, track and album ONE spelling (the most played), found through the key of user_artist.
    Done after the MusicBrainz link, which needs the names as they were sent."""
    n = scalar(con, "SELECT count(*) FROM listens")
    run_sql(con, f"""
        CREATE OR REPLACE TABLE keyed AS
        SELECT *, {key_sql('artist_name')} AS artist_key, {key_sql('track_name')} AS track_key,
               CASE WHEN trim(coalesce(release_name, '')) = '' THEN NULL ELSE {key_sql('release_name')} END AS album_key
        FROM listens""")
    n_raw = {"artists": scalar(con, "SELECT count(DISTINCT artist_name) FROM keyed"),
             "tracks": scalar(con, "SELECT count(DISTINCT (artist_key, track_name)) FROM keyed"),
             "albums": scalar(con, "SELECT count(DISTINCT (artist_key, release_name)) FROM keyed WHERE album_key IS NOT NULL")}
    for name, text, key in (("spell_artist", "artist_name", "artist_key"), ("spell_track", "track_name", "artist_key, track_key"),
                            ("spell_album", "release_name", "artist_key, album_key")):
        where = "WHERE album_key IS NOT NULL" if name == "spell_album" else ""
        run_sql(con, f"""
            CREATE OR REPLACE TABLE {name} AS
            SELECT {key}, {text} AS spelling
            FROM (SELECT {key}, {text}, count(*) AS n FROM keyed {where} GROUP BY {key}, {text})
            QUALIFY row_number() OVER (PARTITION BY {key} ORDER BY n DESC, {text}) = 1""")
    run_sql(con, """
        CREATE OR REPLACE TABLE listens AS
        SELECT k.* EXCLUDE (artist_name, track_name, release_name, artist_key, track_key, album_key),
               sa.spelling AS artist_name, st.spelling AS track_name, sl.spelling AS release_name
        FROM keyed k
        JOIN spell_artist sa ON sa.artist_key = k.artist_key
        JOIN spell_track st ON st.artist_key = k.artist_key AND st.track_key = k.track_key
        LEFT JOIN spell_album sl ON sl.artist_key = k.artist_key AND sl.album_key = k.album_key""")
    assert scalar(con, "SELECT count(*) FROM listens") == n, "standardizing changed the number of listens"
    n_new = {"artists": scalar(con, "SELECT count(DISTINCT artist_name) FROM listens"),
             "tracks": scalar(con, "SELECT count(DISTINCT (artist_name, track_name)) FROM listens"),
             "albums": scalar(con, "SELECT count(DISTINCT (artist_name, release_name)) FROM listens WHERE release_name IS NOT NULL")}
    print("[7/9] Standardizing artist, track and album names")
    for what in n_raw:
        print(f"      {what}: {n_raw[what]:,} spellings became {n_new[what]:,} ({n_raw[what] - n_new[what]:,} merged)")
    log.update({f"{what}_merged": n_raw[what] - n_new[what] for what in n_raw})


# ============================================================
#  8. Make the sessions
# ============================================================

def make_sessions(con, min_gap_seconds, min_len, max_len, log):
    """Cut every user's listens (in time order) into sessions. Give each listen its session_id and position."""
    print(f"[8/9] Making sessions (gap > {min_gap_seconds // 60} min starts a new session, "
          f"{min_len}-{max_len} listens)")
    n_listens = scalar(con, "SELECT count(*) FROM listens")

    # a listen starts a new session if it is the user's first, or the gap to the listen before is longer than min_gap.
    # Counting the starts per user gives the session number inside the user (nr).
    run_sql(con, f"""
        CREATE OR REPLACE TABLE ordered AS
        SELECT *,
               sum(starts) OVER (PARTITION BY user_id ORDER BY {ORDER} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS nr
        FROM (SELECT *, CASE WHEN lag(ts) OVER w IS NULL OR ts - lag(ts) OVER w > {int(min_gap_seconds)} THEN 1 ELSE 0 END AS starts
              FROM listens WINDOW w AS (PARTITION BY user_id ORDER BY {ORDER}))
    """)
    run_sql(con, f"""
        CREATE OR REPLACE TABLE sized AS
        SELECT *, count(*) OVER (PARTITION BY user_id, nr) AS session_size,
               row_number() OVER (PARTITION BY user_id, nr ORDER BY {ORDER}) AS position_in_session
        FROM ordered
    """)

    n_found = scalar(con, "SELECT count(DISTINCT (user_id, nr)) FROM sized")
    # too short sessions are dropped. Long ones keep their first max_len listens.
    run_sql(con, f"""
        CREATE OR REPLACE TABLE sessions AS
        SELECT dense_rank() OVER (ORDER BY user_id, nr) - 1 AS session_id, * EXCLUDE (nr, starts)
        FROM sized WHERE session_size >= {int(min_len)} AND position_in_session <= {int(max_len)}
    """)
    n_kept = scalar(con, "SELECT count(DISTINCT session_id) FROM sessions")
    n_rows = scalar(con, "SELECT count(*) FROM sessions")
    n_users = scalar(con, "SELECT count(DISTINCT user_id) FROM sessions")
    n_short_rows = scalar(con, f"SELECT count(*) FROM sized WHERE session_size < {int(min_len)}")
    n_cut_rows = scalar(con, f"SELECT count(*) FROM sized WHERE session_size >= {int(min_len)} AND position_in_session > {int(max_len)}")
    n_truncated = scalar(con, f"SELECT count(DISTINCT (user_id, nr)) FROM sized WHERE session_size > {int(max_len)}")
    n_too_short = scalar(con, f"SELECT count(DISTINCT (user_id, nr)) FROM sized WHERE session_size < {int(min_len)}")

    # CHECK 1: every listen is either in a session, in a session that was too short, or cut off the end of a long one
    assert n_rows + n_short_rows + n_cut_rows == n_listens, "listens do not add up"
    # CHECK 2: the sessions have the right size
    sizes = con.execute("SELECT min(c), max(c) FROM (SELECT count(*) AS c FROM sessions GROUP BY session_id)").fetchall()[0]
    assert sizes[0] >= min_len and sizes[1] <= max_len, f"session sizes {sizes} are outside {min_len}-{max_len}"
    # CHECK 3: the positions in a session are 1, 2, 3 ... n
    bad = scalar(con, "SELECT count(*) FROM (SELECT session_id FROM sessions GROUP BY session_id "
                      "HAVING max(position_in_session) <> count(*) OR min(position_in_session) <> 1)")
    assert bad == 0, f"{bad} sessions have broken positions"
    # CHECK 4: inside a session no gap is longer than min_gap
    bad = scalar(con, f"""SELECT count(*) FROM (
        SELECT ts - lag(ts) OVER (PARTITION BY session_id ORDER BY position_in_session) AS gap FROM sessions)
        WHERE gap > {int(min_gap_seconds)}""")
    assert bad == 0, f"{bad} gaps inside sessions are longer than the limit"
    # CHECK 5: a session belongs to one user
    assert scalar(con, "SELECT count(*) FROM (SELECT session_id FROM sessions GROUP BY session_id HAVING count(DISTINCT user_id) > 1)") == 0

    print(f"      {n_found:,} sessions found: {n_too_short:,} too short, {n_truncated:,} cut to the first {max_len} listens")
    print(f"      {n_kept:,} sessions kept: {n_rows:,} listens, {n_users:,} users "
          f"(median {con.execute('SELECT median(c) FROM (SELECT count(*) AS c FROM sessions GROUP BY session_id)').fetchall()[0][0]:.0f} listens per session)")
    print("      checks: listens add up, sizes, positions, gaps, one user per session")
    log.update({"listens_before_sessions": n_listens, "sessions_found": n_found, "sessions_too_short": n_too_short,
                "sessions_truncated": n_truncated, "sessions_kept": n_kept, "listens_in_sessions": n_rows,
                "users_with_sessions": n_users})


# ============================================================
#  9. Save
# ============================================================

def save_sessions(con, output, years, buckets, features, settings, log, parquet, csv):
    """Save the sessions. The file name is built from the settings. A settings log goes next to it."""
    print(f"[9/9] Saving to {output}")
    Path(output).mkdir(parents=True, exist_ok=True)
    span = f"{years[0]}" if len(years) == 1 else f"{years[0]}_{years[-1]}"
    stem = f"session_listens_bucket_{min(buckets):02d}_{max(buckets):02d}_{span}"

    extra = [name for name in ("release_year", "genre", "genre_family") if features.get(name)]
    shown = [name for name in ("release_year", "genre") if name in extra]        # in this order, genre_family last
    tail = "".join(", " + name for name in shown + [n for n in extra if n == "genre_family"])
    # the columns of the file. genre and release_year are only there if they were linked.
    query = f"""
        SELECT user_id, year, ts, to_timestamp(ts) AS listen_time_utc,
               track_name AS track_title, artist_name AS artist_title, release_name AS album_title
               {tail}, session_id, position_in_session
        FROM sessions ORDER BY session_id, position_in_session"""
    if parquet:
        run_sql(con, f"COPY ({query}) TO '{Path(output) / (stem + '.parquet')}' (FORMAT parquet)")
        print(f"      {stem}.parquet   ({log['listens_in_sessions']:,} rows)")
    if csv:
        run_sql(con, f"COPY ({query}) TO '{Path(output) / (stem + '.csv')}' (FORMAT csv, HEADER)")
        print(f"      {stem}.csv")

    lines = [f"{stem}", f"made: {datetime.now():%Y-%m-%d %H:%M}", ""]
    lines += [f"{key}: {value}" for key, value in settings.items()]
    lines += ["", "what happened:"] + [f"{key}: {value}" for key, value in log.items()]
    (Path(output) / f"{stem}_settings.txt").write_text("\n".join(lines) + "\n")
    print(f"      {stem}_settings.txt   (years, buckets, cleaning, sessions)")


# ============================================================
#  Run everything
# ============================================================

def run(years, split, features, drop_duplicates, drop_case_repeats, max_same_second,
        min_gap_minutes, min_len, max_len,
        extract_path, mb_path, mbcan_path, genre_tax_path, output,
        parquet=True, csv=False, memory_limit="4GB"):
    """Run all the steps in order. features only decides about release_year, genre and genre_family (all off = no
    MusicBrainz needed, and the run is fast)."""
    print("=" * 60)
    started = time.time()
    if min_len < 1 or max_len < min_len:
        raise ValueError("min_len must be at least 1 and max_len at least min_len")
    features = {name: bool(features.get(name)) for name in ("release_year", "genre", "genre_family")}
    needs_mb = features["release_year"] or features["genre"]
    paths = {"EXTRACT_PATH": extract_path}
    if needs_mb:
        paths.update({"MB_PATH": mb_path, "MBCAN_PATH": mbcan_path})
    if features["genre_family"]:
        paths["GENRE_TAX_PATH"] = genre_tax_path
    check_features = {"year": True, "user_id": True, "artist_title": True, "track_title": True, **features}
    years, buckets, chosen = check_settings(years, split, check_features, drop_duplicates, [], paths)

    work = tempfile.mkdtemp(prefix="sessions_")                     # work files, removed at the end
    con = duckdb.connect(os.path.join(work, "work.duckdb"))
    run_sql(con, f"PRAGMA memory_limit='{memory_limit}'")
    run_sql(con, f"PRAGMA temp_directory='{os.path.join(work, 'spill')}'")
    log = {}
    settings = {"years": f"{years[0]}-{years[-1]}", "buckets": f"{min(buckets)}-{max(buckets)}",
                "drop_duplicates": drop_duplicates, "drop_missing_names": True, "drop_case_repeats": drop_case_repeats,
                "max_same_second": max_same_second, "min_gap_minutes": min_gap_minutes, "min_len": min_len,
                "max_len": max_len, "extra_columns": ", ".join(n for n, on in features.items() if on) or "none"}
    try:
        select_listens(con, extract_path, years, buckets, log)
        remove_duplicates(con, drop_duplicates, log)
        remove_missing_names(con, log)
        remove_case_repeats(con, drop_case_repeats, log)
        remove_bulk_clusters(con, max_same_second, log)
        if needs_mb:
            link_musicbrainz(con, features, mb_path, mbcan_path, genre_tax_path, log)
        else:
            print("[4/6] Linking to MusicBrainz\n      skipped: no genre or release year wanted")
        if features["genre_family"]:
            add_genre_family(con, genre_tax_path, log, mb_path)
        standardize_names(con, log)
        make_sessions(con, int(min_gap_minutes * 60), min_len, max_len, log)
        save_sessions(con, output, years, buckets, features, settings, log, parquet, csv)
    finally:
        con.close()
        shutil.rmtree(work, ignore_errors=True)
    print(f"done ({time.time() - started:.0f} s)")
