"""
listens_slice.py - the listens table.

One row per listen, with the columns you choose. The notebook (Pre-Processing.ipynb) sets the
settings and calls run(). The functions do not read the notebook's variables: everything they
need is passed in as arguments.

Order of the steps:
    1. check the settings   2. select listens      3. drop duplicates
    4. link to MusicBrainz  5. drop missing values 6. save
Linking comes before dropping missing values, because genre and release year do not exist before it.

How a listen gets its genre and release year:
    - the listens are collapsed to distinct songs (artist + title)
    - each song gets match keys and is looked up in MusicBrainz's canonical table -> MusicBrainz ids
      (only the match keys are used. The ids that ListenBrainz sometimes sends along are ignored, so the
      same song gets the same genre in every slice, whichever users are in it)
    - genre        = the most-voted official genre of the recording, otherwise of the artist
    - release year = first release year of the release group of the song's release (1900-2026)
    - genre family = the family of the genre in the taxonomy file (a genre not in the file is its own family)

Use from the notebook:

    from Scripts.listens_slice import run

    features = {"time_stamp": True, "year": True, "user_id": True, "bucket": True, "track_title": True,
                "artist_title": True, "album_title": True, "release_year": True, "genre": True,
                "genre_family": True}

    run(years=YEARS, split=SPLIT, features=features,
        drop_duplicates=DROP_DUPLICATES, drop_missing=DROP_MISSING,
        extract_path=EXTRACT_PATH, mb_path=MB_PATH, mbcan_path=MBCAN_PATH,
        genre_tax_path=GENRE_TAX_PATH, output=OUTPUT, parquet=True, csv=False)

Output file name: listens_bucket_<first>_<last>_<year or first_last year>.parquet
Note: for a very large slice (many years and many buckets) run one or a few years at a time.
"""

import io, os, re, shutil, tarfile, tempfile, time
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

try:                                              # only needed for the MusicBrainz linking
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv
    import zstandard
    from unidecode import unidecode
    LINK_TOOLS_MISSING = None
except ImportError as error:
    LINK_TOOLS_MISSING = str(error)

# feature name -> (column inside the work table, is it text?)
COLUMNS = {
    "time_stamp":   ("ts", False),
    "year":         ("year", False),
    "user_id":      ("user_id", False),
    "bucket":       ("bucket", False),
    "track_title":  ("track_name", True),
    "artist_title": ("artist_name", True),
    "album_title":  ("release_name", True),
    "release_year": ("release_year", False),
    "genre":        ("genre", True),
    "genre_family": ("genre_family", True),
}
FIRST_YEAR, LAST_YEAR = 2002, 2026


def run_sql(con, sql):
    """Run a SQL statement that creates or changes something and finish it completely."""
    con.execute(sql).fetchall()


def scalar(con, sql):
    """Run a query that returns one number, and give back that number."""
    return con.execute(sql).fetchall()[0][0]


def key_sql(column):
    """SQL that makes a name comparable: lower case, no accents, "&amp;" read as "&", only letters and digits
    (any alphabet). A name with no letters or digits at all (like "???") keeps its own lower-cased text, so such
    names are not merged. Used for artists (user_artist, sessions) and albums (sessions), so they all agree."""
    cleaned = f"regexp_replace(lower(strip_accents(replace({column}, '&amp;', '&'))), '[^\\p{{L}}\\p{{N}}]+', '', 'g')"
    return f"CASE WHEN {cleaned} = '' THEN lower(trim({column})) ELSE {cleaned} END"


# ============================================================
#  1. Check the settings
# ============================================================

def check_settings(years, split, features, drop_duplicates, drop_missing, paths):
    """Turn years and split into plain lists and stop if something does not fit together."""
    print("[1/6] Checking the settings")
    missing_paths = [f"{name}: {path}" for name, path in paths.items() if not os.path.exists(path)]
    if missing_paths:                                # stop early, before anything slow starts
        raise FileNotFoundError("these paths do not exist:\n  " + "\n  ".join(missing_paths))
    print(f"      paths:    all {len(paths)} found")

    years = list(range(FIRST_YEAR, LAST_YEAR + 1)) if years is None else list(years)     # None = all years
    buckets = list(range(0, 100)) if split is None else list(split)                      # None = all buckets
    chosen = [name for name, on in features.items() if on]

    if not years or any(y < FIRST_YEAR or y > LAST_YEAR for y in years):
        raise ValueError(f"years must be between {FIRST_YEAR} and {LAST_YEAR}")
    if not buckets or any(b < 0 or b > 99 for b in buckets):
        raise ValueError("split (buckets) must be between 0 and 99")
    for column in drop_missing:                      # a column we drop on must be in the output
        if column not in chosen:
            raise ValueError(f"drop_missing has '{column}', but that feature is switched off")
    if "genre_family" in chosen and "genre" not in chosen:      # the family is looked up from the genre
        raise ValueError("genre_family needs genre: switch genre on too")
    if ("genre" in chosen or "release_year" in chosen) and LINK_TOOLS_MISSING:
        raise ImportError(f"{LINK_TOOLS_MISSING}. Install: pip install duckdb pyarrow zstandard unidecode")

    print(f"      years:    {years[0]}-{years[-1]} ({len(years)} years)")
    print(f"      buckets:  {min(buckets)}-{max(buckets)} ({len(buckets)} buckets)")
    print(f"      features: {', '.join(chosen)}")
    print(f"      cleaning: drop duplicates = {drop_duplicates}, drop missing = {drop_missing}")
    return years, buckets, chosen


# ============================================================
#  2. Select the listens
# ============================================================

def select_listens(con, extract_path, years, buckets, log):
    """Read the listens of the chosen years and users from the extract into the work table `listens`."""
    print(f"[2/6] Selecting listens from {extract_path}")
    start = time.time()
    users = pd.read_csv(Path(extract_path) / "cohort_users.csv")
    keep_users = users[users["bucket"].isin(buckets)][["user_id", "bucket"]]      # bucket is kept as a column
    con.register("keep_users", keep_users)

    folders = [f"{extract_path}/extract/year={y}/*.parquet" for y in years]       # * = all files of the year
    run_sql(con, f"""
        CREATE OR REPLACE TABLE listens AS
        SELECT p.user_id, k.bucket::INTEGER AS bucket, p.ts, p.year,
               coalesce(p.artist_name, '') AS artist_name,
               coalesce(p.track_name, '')  AS track_name,
               p.release_name,
               coalesce(p.is_dup, false)   AS is_dup
        FROM read_parquet({folders!r}) p
        JOIN keep_users k ON k.user_id = p.user_id                                   -- only the chosen users
    """)
    n_listens = scalar(con, "SELECT count(*) FROM listens")
    n_users = scalar(con, "SELECT count(DISTINCT user_id) FROM listens")

    # CHECK: the extract has its own table with the listens per user and year. Ours must add up to it.
    year_counts = pd.read_csv(Path(extract_path) / "cohort_year_counts.csv")
    wanted = year_counts[year_counts["year"].isin(years) & year_counts["user_id"].isin(keep_users["user_id"])]
    expected = int(wanted["listens"].sum())
    assert n_listens == expected, f"listens do not add up: {n_listens:,} read, {expected:,} expected"

    print(f"      {n_listens:,} listens, {n_users:,} users ({time.time() - start:.0f} s)")
    print("      check: the same number as the extract's own counts")
    log["listens_selected"] = n_listens
    log["users"] = n_users


# ============================================================
#  3. Drop duplicates
# ============================================================

def remove_duplicates(con, drop_duplicates, log):
    """Drop listens flagged is_dup (same user, second, artist and track)."""
    print("[3/6] Dropping duplicates")
    if not drop_duplicates:
        print("      skipped (drop_duplicates = False)")
        log["duplicates_dropped"] = 0
        return
    n_total = scalar(con, "SELECT count(*) FROM listens")
    dups = scalar(con, "SELECT count(*) FROM listens WHERE is_dup")
    run_sql(con, "DELETE FROM listens WHERE is_dup")
    print(f"      duplicates dropped (is_dup): {dups:,} ({dups / n_total:.1%}), {n_total - dups:,} listens left")
    log["duplicates_dropped"] = dups


# ============================================================
#  4. Link to MusicBrainz (genre, release year)
# ============================================================

def make_key(artist, title):
    """MusicBrainz's own recipe: artist + title, only letters/digits, lowercase, then unidecode."""
    return unidecode(re.sub(r"[^\w]+", "", artist + title).lower())


FEAT = r"\s+(feat\.?|ft\.?|featuring)\s.*$"
ARTIST_SPLIT = re.compile(r"\s*(?:;|,|&|\band\b|\bx\b)\s*", re.I)
FEAT_IN_TITLE = re.compile(r"[\(\[]\s*(?:feat\.?|ft\.?|featuring|with)\s+([^\)\]]+)[\)\]]", re.I)


def clean_title(title):
    title = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", title)          # R1: drop brackets
    title = title.split(" - ")[0]                                # R2: cut at " - "
    title = re.sub(FEAT, "", title, flags=re.I)                  # R3: cut feat.
    return title.strip()


def clean_artist(artist):
    return re.sub(FEAT, "", artist, flags=re.I).strip()


def make_clean_key(artist, title):
    t = clean_title(title) or title                              # if cleaning leaves nothing, keep the title
    return make_key(clean_artist(artist), t)


def make_collab_key(artist, title):
    """Key for 'A, B' -> 'A feat B'. Empty if the artist field has only one artist."""
    parts = [p for p in ARTIST_SPLIT.split(clean_artist(artist)) if p.strip()]
    if len(parts) < 2:
        return ""
    return make_key(parts[0] + " feat " + " ".join(parts[1:]), clean_title(title) or title)


def make_title_feat_key(artist, title):
    """Key for 'A' + 'Song (feat. B)' -> 'A feat B' + 'Song'. Empty if the title has no feat. part."""
    m = FEAT_IN_TITLE.search(title)
    if not m:
        return ""
    names = [p for p in ARTIST_SPLIT.split(m.group(1)) if p.strip()]
    return make_key(clean_artist(artist) + " feat " + " ".join(names), clean_title(title) or title)


class Stream(io.RawIOBase):
    """Makes the stream from the archive look like a normal file that can only be read forward."""
    def __init__(self, f):
        self.f = f
    def readable(self):
        return True
    def readinto(self, b):
        data = self.f.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_canonical(mbcan_path):
    """Opens the canonical dump (.tar.zst) and returns a stream of the canonical csv, without unpacking it."""
    reader = zstandard.ZstdDecompressor().stream_reader(open(mbcan_path, "rb"))
    tar = tarfile.open(fileobj=reader, mode="r|")
    for member in tar:
        if member.name.endswith("canonical/canonical_musicbrainz_data.csv"):
            return io.BufferedReader(Stream(tar.extractfile(member)), buffer_size=16 * 1024 * 1024)
    raise ValueError("canonical csv not found in the archive")


def tsv(mb_path, name, columns):
    """SQL for reading one MusicBrainz table (tab-separated, no header, a backslash-N marks a missing value)."""
    cols = ", ".join(f"'{c}': 'VARCHAR'" for c in columns)
    return (f"read_csv('{Path(mb_path) / name}', delim='\\t', header=false, quote='', escape='', nullstr='\\N', "
            f"columns={{{cols}}}, auto_detect=false, strict_mode=false, ignore_errors=true)")


def find_in_canonical(con, songs, mbcan_path):
    """Look the songs up in MusicBrainz's canonical table. Creates the table `linked`: one row per song, with ids."""
    start = time.time()
    # four keys per song: plain, cleaned, collab and title-feat
    songs["key_plain"] = [make_key(a, t) for a, t in zip(songs["artist_name"], songs["track_name"])]
    songs["key_clean"] = [make_clean_key(a, t) for a, t in zip(songs["artist_name"], songs["track_name"])]
    songs["key_collab"] = [make_collab_key(a, t) for a, t in zip(songs["artist_name"], songs["track_name"])]
    songs["key_title_feat"] = [make_title_feat_key(a, t) for a, t in zip(songs["artist_name"], songs["track_name"])]
    no_name = (songs["artist_name"].str.strip() == "") | (songs["track_name"].str.strip() == "")
    songs.loc[no_name, ["key_plain", "key_clean", "key_collab", "key_title_feat"]] = ""      # cannot be looked up

    keys = set(songs["key_plain"]) | set(songs["key_clean"]) | set(songs["key_collab"]) | set(songs["key_title_feat"])
    keys.discard("")
    print(f"      {len(songs):,} distinct songs, {len(keys):,} keys to look for. Reading the canonical table ...")

    columns = ["artist_mbids", "release_mbid", "recording_mbid", "combined_lookup", "score"]
    all_columns = ["id", "artist_credit_id", "artist_mbids", "artist_credit_name", "release_mbid", "release_name",
                   "recording_mbid", "recording_name", "combined_lookup", "score"]
    value_set = pa.array(list(keys))
    csv_reader = pacsv.open_csv(
        open_canonical(mbcan_path),
        read_options=pacsv.ReadOptions(block_size=32 * 1024 * 1024),
        convert_options=pacsv.ConvertOptions(column_types={c: pa.string() for c in all_columns}, include_columns=columns),
    )
    found = []
    for block in csv_reader:
        found.append(block.filter(pc.is_in(block["combined_lookup"], value_set=value_set)))     # only rows with one of our keys
    canon_hits = pa.Table.from_batches(found)
    print(f"      canonical table read, {canon_hits.num_rows:,} rows have one of our keys ({time.time() - start:.0f} s)")

    con.register("songs", songs)
    con.register("canon_hits", canon_hits)
    run_sql(con, """
        CREATE OR REPLACE TABLE linked AS
        WITH canon AS (
            SELECT combined_lookup, recording_mbid, release_mbid,
                   nullif(split_part(regexp_replace(artist_mbids, '[{}" ]', '', 'g'), ',', 1), '') AS artist_mbid
            FROM canon_hits
            QUALIFY row_number() OVER (PARTITION BY combined_lookup ORDER BY score::BIGINT) = 1
        )
        SELECT s.artist_name, s.track_name,
               coalesce(p.recording_mbid, c.recording_mbid, d.recording_mbid, f.recording_mbid) AS recording_mbid,
               coalesce(p.artist_mbid,    c.artist_mbid,    d.artist_mbid,    f.artist_mbid)    AS artist_mbid,
               coalesce(p.release_mbid,   c.release_mbid,   d.release_mbid,   f.release_mbid)   AS release_mbid
        FROM songs s
        LEFT JOIN canon p ON p.combined_lookup = s.key_plain AND s.key_plain <> ''
        LEFT JOIN canon c ON c.combined_lookup = s.key_clean AND s.key_clean <> ''
        LEFT JOIN canon d ON d.combined_lookup = s.key_collab AND s.key_collab <> ''
        LEFT JOIN canon f ON f.combined_lookup = s.key_title_feat AND s.key_title_feat <> ''
    """)


def find_genres(con, mb_path):
    """Creates the tables `rec_genre` and `artist_genre`: the most-voted official genre per recording / artist."""
    start = time.time()
    run_sql(con, f"CREATE OR REPLACE TABLE genre AS SELECT name FROM {tsv(mb_path, 'genre', ['id', 'gid', 'name'])}")
    run_sql(con, f"""CREATE OR REPLACE TABLE genre_tag AS
                     SELECT t.id::BIGINT AS tag_id, t.name AS genre
                     FROM {tsv(mb_path, 'tag', ['id', 'name'])} t WHERE t.name IN (SELECT name FROM genre)""")

    run_sql(con, f"""CREATE OR REPLACE TABLE rec AS
                     SELECT id::BIGINT AS id, gid FROM {tsv(mb_path, 'recording', ['id', 'gid', 'name', 'ac', 'length'])}
                     WHERE gid IN (SELECT recording_mbid FROM linked WHERE recording_mbid IS NOT NULL)""")
    run_sql(con, f"""CREATE OR REPLACE TABLE rec_genre AS
                     SELECT r.gid, g.genre
                     FROM {tsv(mb_path, 'recording_tag', ['recording', 'tag', 'count'])} x
                     JOIN rec r ON r.id = x.recording::BIGINT
                     JOIN genre_tag g ON g.tag_id = x.tag::BIGINT
                     WHERE x.count::INT > 0
                     QUALIFY row_number() OVER (PARTITION BY r.gid ORDER BY x.count::INT DESC, g.genre) = 1""")

    artist_columns = ['id', 'gid', 'name', 'sort_name', 'begin_y', 'begin_m', 'begin_d', 'end_y', 'end_m', 'end_d',
                      'type', 'area', 'gender', 'comment']
    run_sql(con, f"""CREATE OR REPLACE TABLE art AS
                     SELECT id::BIGINT AS id, gid FROM {tsv(mb_path, 'artist', artist_columns)}
                     WHERE gid IN (SELECT artist_mbid FROM linked WHERE artist_mbid IS NOT NULL)""")
    run_sql(con, f"""CREATE OR REPLACE TABLE artist_genre AS
                     SELECT a.gid, g.genre
                     FROM {tsv(mb_path, 'artist_tag', ['artist', 'tag', 'count'])} x
                     JOIN art a ON a.id = x.artist::BIGINT
                     JOIN genre_tag g ON g.tag_id = x.tag::BIGINT
                     WHERE x.count::INT > 0
                     QUALIFY row_number() OVER (PARTITION BY a.gid ORDER BY x.count::INT DESC, g.genre) = 1""")
    print(f"      genres found for {scalar(con, 'SELECT count(*) FROM rec_genre'):,} recordings and "
          f"{scalar(con, 'SELECT count(*) FROM artist_genre'):,} artists ({time.time() - start:.0f} s)")


def find_release_years(con, mb_path):
    """Creates the table `rel_year`: release id -> first release year of its release group (1900-2026, else empty)."""
    start = time.time()
    release_columns = ["id", "gid", "name", "artist_credit", "release_group", "status", "packaging", "language",
                       "script", "barcode", "comment", "edits_pending", "quality", "last_updated"]
    meta_columns = ["id", "release_count", "first_release_date_year", "first_release_date_month",
                    "first_release_date_day", "rating", "rating_count"]
    run_sql(con, f"""CREATE OR REPLACE TABLE rel AS
                     SELECT gid AS release_mbid, release_group::BIGINT AS release_group
                     FROM {tsv(mb_path, 'release', release_columns)}
                     WHERE gid IN (SELECT release_mbid FROM linked WHERE release_mbid IS NOT NULL)""")
    run_sql(con, f"""CREATE OR REPLACE TABLE rel_year AS
                     SELECT r.release_mbid,
                            CASE WHEN m.first_release_date_year::INT BETWEEN 1900 AND 2026
                                 THEN m.first_release_date_year::INT END AS release_year
                     FROM rel r
                     LEFT JOIN {tsv(mb_path, 'release_group_meta', meta_columns)} m ON m.id::BIGINT = r.release_group""")
    assert scalar(con, "SELECT count(*) - count(DISTINCT release_mbid) FROM rel_year") == 0, "a release appears twice"
    print(f"      release year found for {scalar(con, 'SELECT count(release_year) FROM rel_year'):,} releases ({time.time() - start:.0f} s)")


def link_musicbrainz(con, features, mb_path, mbcan_path, genre_tax_path, log):
    """Add genre and release year to the listens. Only runs if one of them is switched on."""
    print("[4/6] Linking to MusicBrainz")
    want_genre = bool(features.get("genre"))
    want_year = bool(features.get("release_year"))
    if not (want_genre or want_year):
        print("      skipped: no MusicBrainz feature selected")
        return

    # one row per distinct song (artist + title). The ids that ListenBrainz sometimes sends along are NOT used:
    # they exist for only some listens, so a song's genre would depend on which users are in the slice.
    songs = con.sql("SELECT DISTINCT artist_name, track_name FROM listens").df()
    find_in_canonical(con, songs, mbcan_path)
    if want_genre:
        find_genres(con, mb_path)
    if want_year:
        find_release_years(con, mb_path)

    # one row per song with what we want to add to the listens
    genre_join = "LEFT JOIN rec_genre rg ON rg.gid = l.recording_mbid LEFT JOIN artist_genre ag ON ag.gid = l.artist_mbid" if want_genre else ""
    genre_expr = "coalesce(rg.genre, ag.genre)" if want_genre else "NULL::VARCHAR"
    source_expr = "CASE WHEN rg.genre IS NOT NULL THEN 'recording' WHEN ag.genre IS NOT NULL THEN 'artist' ELSE 'none' END" if want_genre else "'none'"
    year_join = "LEFT JOIN rel_year ry ON ry.release_mbid = l.release_mbid" if want_year else ""
    year_expr = "ry.release_year" if want_year else "NULL::INTEGER"
    run_sql(con, f"""
        CREATE OR REPLACE TABLE song_info AS
        SELECT l.artist_name, l.track_name, {genre_expr} AS genre, {source_expr} AS genre_source,
               {year_expr} AS release_year,
               (l.recording_mbid IS NOT NULL OR l.artist_mbid IS NOT NULL) AS found
        FROM linked l {genre_join} {year_join}
    """)
    assert scalar(con, "SELECT count(*) - count(DISTINCT (artist_name, track_name)) FROM song_info") == 0, "a song appears twice"

    # put it on the listens (LEFT JOIN: listens without a match stay, with empty values)
    n_before = scalar(con, "SELECT count(*) FROM listens")
    run_sql(con, """
        CREATE OR REPLACE TABLE listens AS
        SELECT l.*, s.genre, s.genre_source, s.release_year, coalesce(s.found, false) AS found
        FROM listens l LEFT JOIN song_info s ON s.artist_name = l.artist_name AND s.track_name = l.track_name
    """)
    assert scalar(con, "SELECT count(*) FROM listens") == n_before, "the join changed the number of listens"

    n = n_before
    found = scalar(con, "SELECT count(*) FROM listens WHERE found")
    print(f"      songs found in MusicBrainz: {found / n:.1%} of the listens")
    if want_genre:
        by_source = dict(con.execute("SELECT genre_source, count(*) FROM listens GROUP BY 1").fetchall())
        print(f"      genre found for {(by_source.get('recording', 0) + by_source.get('artist', 0)) / n:.1%} of the listens "
              f"(recording {by_source.get('recording', 0) / n:.1%}, artist {by_source.get('artist', 0) / n:.1%})")
    if want_year:
        print(f"      release year found for {scalar(con, 'SELECT count(release_year) FROM listens') / n:.1%} of the listens")
    log["listens_found_in_musicbrainz"] = found


def add_genre_family(con, genre_tax_path, log, mb_path):
    """Add the column genre_family: the family of each genre. The families are built from the MusicBrainz genre
    relationships (subgenre of, fusion of) by build_taxonomy() in genre_taxonomy.py, and saved to genre_tax_path.
    A genre that is not in the taxonomy is its own family (like the top-level genres in it)."""
    from .genre_taxonomy import build_taxonomy
    links_path = os.path.join(os.path.dirname(genre_tax_path), "l_genre_genre")      # next to the taxonomy file
    taxonomy = build_taxonomy(mb_path, links_path, output=genre_tax_path)["family"].reset_index()
    assert taxonomy["genre"].is_unique, "a genre appears twice in the taxonomy file"
    con.register("taxonomy", taxonomy)
    n_before = scalar(con, "SELECT count(*) FROM listens")
    run_sql(con, """
        CREATE OR REPLACE TABLE listens AS
        SELECT l.*, coalesce(t.family, l.genre) AS genre_family
        FROM listens l LEFT JOIN taxonomy t ON t.genre = l.genre
    """)
    assert scalar(con, "SELECT count(*) FROM listens") == n_before, "the join changed the number of listens"
    n_genre = scalar(con, "SELECT count(genre) FROM listens")
    n_missing = scalar(con, "SELECT count(*) FROM listens l ANTI JOIN taxonomy t ON t.genre = l.genre WHERE l.genre IS NOT NULL")
    n_families = scalar(con, "SELECT count(DISTINCT genre_family) FROM listens")
    print(f"      genre family: {n_families:,} different families. "
          f"{n_missing:,} listens ({n_missing / max(n_genre, 1):.1%} of those with a genre) have a genre that is not in it, "
          f"and use the genre as the family")
    log["listens_genre_not_in_taxonomy"] = n_missing


# ============================================================
#  5. Drop missing values
# ============================================================

def remove_missing(con, drop_missing, log):
    """Drop rows with no value in the columns of drop_missing. Totals are counted BEFORE this drop."""
    print("[5/6] Dropping missing values")
    totals_before = scalar(con, "SELECT count(*) FROM listens")
    log["listens_before_missing_drop"] = totals_before
    log["missing_dropped"] = {}
    for feature in drop_missing:
        column, is_text = COLUMNS[feature]
        missing = f"{column} IS NULL OR trim({column}) = ''" if is_text else f"{column} IS NULL"
        n_missing = scalar(con, f"SELECT count(*) FROM listens WHERE {missing}")
        run_sql(con, f"DELETE FROM listens WHERE {missing}")
        log["missing_dropped"][feature] = n_missing
        print(f"      no '{feature}': {n_missing:,} listens dropped ({n_missing / totals_before:.1%} of all)")
    if not drop_missing:
        print("      skipped (drop_missing is empty)")
    left = scalar(con, "SELECT count(*) FROM listens")
    print(f"      {left:,} listens left (totals kept for coverage: {totals_before:,})")
    log["listens_saved"] = left
    return left


# ============================================================
#  6. Save
# ============================================================

def save_outputs(con, output, years, buckets, chosen, settings, log, parquet, csv):
    """File names are built from the settings. A settings log goes next to the files."""
    print(f"[6/6] Saving to {output}")
    Path(output).mkdir(parents=True, exist_ok=True)
    span = f"{years[0]}" if len(years) == 1 else f"{years[0]}_{years[-1]}"
    stem = f"listens_bucket_{min(buckets):02d}_{max(buckets):02d}_{span}"

    select = ", ".join(f"{COLUMNS[name][0]} AS {name}" for name in chosen)        # in the order of the features
    query = f"SELECT {select} FROM listens ORDER BY user_id, ts"
    if parquet:
        run_sql(con, f"COPY ({query}) TO '{Path(output) / (stem + '.parquet')}' (FORMAT parquet)")
        print(f"      {stem}.parquet   ({log['listens_saved']:,} rows)")
    if csv:
        run_sql(con, f"COPY ({query}) TO '{Path(output) / (stem + '.csv')}' (FORMAT csv, HEADER)")
        print(f"      {stem}.csv")

    lines = [f"{stem}", f"made: {datetime.now():%Y-%m-%d %H:%M}", ""]
    lines += [f"{key}: {value}" for key, value in settings.items()]
    lines += ["", "what happened:"] + [f"{key}: {value}" for key, value in log.items()]
    (Path(output) / f"{stem}_settings.txt").write_text("\n".join(lines) + "\n")
    print(f"      {stem}_settings.txt   (years, buckets, cleaning, rows dropped)")


# ============================================================
#  Run everything
# ============================================================

def run(years, split, features, drop_duplicates, drop_missing,
        extract_path, mb_path, mbcan_path, genre_tax_path, output,
        parquet=True, csv=False, memory_limit="4GB"):
    """Run all the steps in order."""
    print("=" * 60)
    started = time.time()
    paths = {"EXTRACT_PATH": extract_path, "MB_PATH": mb_path, "MBCAN_PATH": mbcan_path, "GENRE_TAX_PATH": genre_tax_path}
    years, buckets, chosen = check_settings(years, split, features, drop_duplicates, drop_missing, paths)

    work = tempfile.mkdtemp(prefix="listens_slice_")                # work files, removed at the end
    con = duckdb.connect(os.path.join(work, "work.duckdb"))
    run_sql(con, f"PRAGMA memory_limit='{memory_limit}'")
    run_sql(con, f"PRAGMA temp_directory='{os.path.join(work, 'spill')}'")
    log = {}
    settings = {"years": f"{years[0]}-{years[-1]}", "buckets": f"{min(buckets)}-{max(buckets)}",
                "features": ", ".join(chosen), "drop_duplicates": drop_duplicates, "drop_missing": drop_missing}
    try:
        select_listens(con, extract_path, years, buckets, log)
        remove_duplicates(con, drop_duplicates, log)
        link_musicbrainz(con, features, mb_path, mbcan_path, genre_tax_path, log)
        if features.get("genre_family"):
            add_genre_family(con, genre_tax_path, log, mb_path)
        remove_missing(con, drop_missing, log)
        save_outputs(con, output, years, buckets, chosen, settings, log, parquet, csv)
    finally:
        con.close()
        shutil.rmtree(work, ignore_errors=True)
    print(f"done ({time.time() - started:.0f} s)")
