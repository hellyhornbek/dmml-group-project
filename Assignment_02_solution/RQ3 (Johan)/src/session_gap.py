"""
session_gap.py - how much does MIN_GAP_MINUTES change the number of sessions?

Used by 00_session_gap_experiment.ipynb. The cleaning and the session cutting are NOT copied: they are imported
from the Pre-Processing scripts (Scripts/sessions.py), so the sessions here are made exactly like the ones in
section 5 of Pre-Processing.ipynb. Only the gap changes between the runs.

    con, log = load_clean_listens(EXTRACT_PATH, YEARS, SPLIT, ...)    # steps 2-6 of sessions.py, once
    results = sessions_per_gap(con, GAPS, MIN_LEN, MAX_LEN, BASE_GAP)  # step 8 of sessions.py, once per gap
    median_pause(con)                                                  # the typical pause between two listens

Not done here: the MusicBrainz link and the name standardizing. Neither drops a listen or changes a time stamp,
so the number of sessions does not depend on them.
"""

import contextlib, io, os, shutil, sys, tempfile
from pathlib import Path

import duckdb
import pandas as pd

# the Pre-Processing scripts live in ../Pre-Processing/Scripts
PRE_PROCESSING = Path(__file__).resolve().parents[2] / "Pre-Processing"
if str(PRE_PROCESSING) not in sys.path:
    sys.path.insert(0, str(PRE_PROCESSING))

from Scripts.listens_slice import check_settings, remove_duplicates, run_sql, scalar, select_listens  # noqa: E402
from Scripts.sessions import (ORDER, make_sessions, remove_bulk_clusters, remove_case_repeats,        # noqa: E402
                              remove_missing_names)

_WORK_DIRS = {}        # connection -> its temporary work folder


def load_clean_listens(extract_path, years, split, drop_duplicates=True, drop_case_repeats=True,
                       max_same_second=5, memory_limit="4GB"):
    """Read the listens and clean them like sessions.py (steps 2-6). Returns an open DuckDB connection with the
    table `listens`, and the log of what the cleaning dropped. Close it with close(con) at the end."""
    features = {"year": True, "user_id": True, "artist_title": True, "track_title": True}
    years, buckets, _ = check_settings(years, split, features, drop_duplicates, [], {"EXTRACT_PATH": extract_path})
    work = tempfile.mkdtemp(prefix="session_gap_")
    con = duckdb.connect(os.path.join(work, "work.duckdb"))
    _WORK_DIRS[id(con)] = work
    run_sql(con, f"PRAGMA memory_limit='{memory_limit}'")
    run_sql(con, f"PRAGMA temp_directory='{os.path.join(work, 'spill')}'")
    log = {}
    select_listens(con, extract_path, years, buckets, log)
    remove_duplicates(con, drop_duplicates, log)
    remove_missing_names(con, log)
    remove_case_repeats(con, drop_case_repeats, log)
    remove_bulk_clusters(con, max_same_second, log)
    log["listens_before_sessions"] = scalar(con, "SELECT count(*) FROM listens")
    return con, log


def close(con):
    """Close the connection and remove its work files."""
    con.close()
    shutil.rmtree(_WORK_DIRS.pop(id(con), ""), ignore_errors=True)


def sessions_per_gap(con, gaps, min_len, max_len, base_gap):
    """Cut the listens into sessions once per gap (minutes) with sessions.py's make_sessions (its checks run too).
    One row per gap, with the change against base_gap."""
    rows = []
    for gap in gaps:
        log = {}
        with contextlib.redirect_stdout(io.StringIO()):     # make_sessions prints a lot. The table says it all
            make_sessions(con, int(gap * 60), min_len, max_len, log)
        median = scalar(con, "SELECT median(c) FROM (SELECT count(*) AS c FROM sessions GROUP BY session_id)")
        rows.append({"min_gap_minutes": gap, "sessions_found": log["sessions_found"],
                     "sessions_kept": log["sessions_kept"], "listens_in_sessions": log["listens_in_sessions"],
                     "median_session_length": median})
    df = pd.DataFrame(rows)
    base = df.set_index("min_gap_minutes").loc[base_gap]
    for column in ("sessions_found", "sessions_kept"):
        df[f"{column}_vs_{base_gap}"] = (df[column] / base[column] - 1).map("{:+.1%}".format)
    return df


def median_pause(con):
    """The median pause in minutes between a listen and the user's listen before it (same order as sessions.py)."""
    return scalar(con, f"""
        SELECT median(gap) FROM (
            SELECT (ts - lag(ts) OVER (PARTITION BY user_id ORDER BY {ORDER})) / 60.0 AS gap FROM listens)
        WHERE gap IS NOT NULL""")
