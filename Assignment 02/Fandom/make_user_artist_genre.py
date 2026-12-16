"""Makes user / artist / genre tables from the full ListenBrainz extract, one CSV per year.
Same columns as sample_2023_artist+genre.csv (the input of death-of-fandom.ipynb), plus a listen count.

The extract (Extract/extract/year=*/part-*.parquet) has no genre, so genre is looked up in the
MusicBrainz full database tables. That is step 1, done once. Step 2 writes the yearly CSVs.

STEP 1 - build the genre lookup (once; needs the unpacked MusicBrainz Full dump, folder 'mbdump'
         with the tables artist, tag, genre, artist_tag, recording, recording_tag):
    python make_user_artist_genre.py lookup --mb "<path>/MusicBrainz Full/tables/mbdump"

STEP 2 - write the CSVs:
    python make_user_artist_genre.py extract 2023              # one year
    python make_user_artist_genre.py extract 2019 2023         # every year from 2019 to 2023
    python make_user_artist_genre.py extract all               # every year in the extract
  -> <out>/user_artist_genre_<year>.csv  (default out: Fandom/extract_csv)

Output columns, one row per (user, artist, genre) with how many listens it covers:
    user_id, artist, genre, listens
  Rows are counts, not single listens (one year is ~100M listens, too big for a per-listen CSV).
  In the notebook, replace .size() with ["listens"].sum(), e.g.
      df.groupby(["user_id", "genre"])["listens"].sum()

Rules (as in the test sample, see Samples/README_sample_2023_600users.md):
  - exact repeats (is_dup) are dropped
  - artist is lowercased and stripped; empty names are missing and those listens are dropped
  - genre = most-voted official MusicBrainz genre of the song (recording); if none, of the artist
    (ties: first alphabetically). Missing genre stays empty, so genre coverage can still be measured.
  - song: found by the recording_mbid in the listen (the sample also matched songs by artist + title
    through the MusicBrainz Canonical dump; that step is not done here, so song genres are rarer).
  - artist: found by the artist_mbid in the listen; if none, by the lowercased artist name. When
    several MusicBrainz artists share that name, the one with the most genre votes is used.
"""
import argparse
import sys
import time
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
EXTRACT = HERE.parent / "Extract" / "extract"
LOOKUP = HERE / "mb_lookup"
OUT = HERE / "extract_csv"

t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def connect(tmp_dir):
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='4GB'")
    con.execute(f"PRAGMA temp_directory='{Path(tmp_dir).as_posix()}'")
    return con


# ---------------------------------------------------------------- step 1: MusicBrainz genre lookup

def tsv(mb, name, cols):
    """A MusicBrainz dump table (tab-separated, no header, \\N = null); only the first len(cols) columns are named."""
    c = ", ".join(f"'{k}': 'VARCHAR'" for k in cols)
    return (f"read_csv('{(Path(mb) / name).as_posix()}', delim='\\t', header=false, quote='', escape='', "
            f"nullstr='\\N', columns={{{c}}}, auto_detect=false, strict_mode=false, ignore_errors=true)")


def build_lookup(mb, lookup):
    mb = Path(mb)
    for t in ["artist", "tag", "genre", "artist_tag", "recording", "recording_tag"]:
        if not (mb / t).is_file():
            sys.exit(f"MusicBrainz table '{t}' not found in {mb}")
    lookup.mkdir(parents=True, exist_ok=True)
    con = connect(lookup / ".duckdb_tmp")

    # Tags that are official MusicBrainz genres
    con.execute(f"""create table genre_tag as
        select t.id::bigint id, t.name from {tsv(mb, 'tag', ['id', 'name'])} t
        where t.name in (select name from {tsv(mb, 'genre', ['id', 'gid', 'name'])})""")
    log(f"genres: {con.execute('select count(*) from genre_tag').fetchone()[0]:,}")

    # Artist: most-voted genre (ties alphabetical) and its genre votes
    con.execute(f"""create table artist_genre as
        select x.artist::bigint artist_id,
               arg_min(g.name, (-x.count::int, g.name)) genre,
               sum(x.count::int) genre_votes
        from {tsv(mb, 'artist_tag', ['artist', 'tag', 'count'])} x join genre_tag g on g.id = x.tag::bigint
        where x.count::int > 0
        group by 1""")
    con.execute(f"""create table artist_g as
        select a.gid, nullif(lower(trim(a.name)), '') name_key, ag.genre, ag.genre_votes
        from {tsv(mb, 'artist', ['id', 'gid', 'name'])} a join artist_genre ag on ag.artist_id = a.id::bigint""")
    con.execute(f"copy (select gid as artist_mbid, genre from artist_g) to '{(lookup / 'artist_genre_by_mbid.parquet').as_posix()}'")
    con.execute(f"""copy (select name_key as artist, arg_min(genre, (-genre_votes, gid)) genre
                          from artist_g where name_key is not null group by 1)
                    to '{(lookup / 'artist_genre_by_name.parquet').as_posix()}'""")
    log(f"artists with a genre: {con.execute('select count(*) from artist_g').fetchone()[0]:,}")

    # Recording (song): most-voted genre (ties alphabetical)
    con.execute(f"""create table rec_genre as
        select x.recording::bigint recording_id, arg_min(g.name, (-x.count::int, g.name)) genre
        from {tsv(mb, 'recording_tag', ['recording', 'tag', 'count'])} x join genre_tag g on g.id = x.tag::bigint
        where x.count::int > 0
        group by 1""")
    con.execute(f"""copy (select r.gid as recording_mbid, rg.genre
                          from {tsv(mb, 'recording', ['id', 'gid'])} r join rec_genre rg on rg.recording_id = r.id::bigint)
                    to '{(lookup / 'recording_genre.parquet').as_posix()}'""")
    log(f"recordings with a genre: {con.execute('select count(*) from rec_genre').fetchone()[0]:,}")
    log(f"lookup written to {lookup}")


# ---------------------------------------------------------------- step 2: yearly CSVs

def years_from(args):
    available = sorted(int(p.name.split("=")[1]) for p in EXTRACT.glob("year=*") if p.is_dir())
    if not args or args[0] == "all":
        return available
    lo = int(args[0])
    hi = int(args[1]) if len(args) > 1 else lo
    years = [y for y in available if lo <= y <= hi]
    if not years:
        sys.exit(f"No year folders for {lo}-{hi} in {EXTRACT}")
    return years


def write_year_csvs(years, lookup, out):
    for f in ["recording_genre", "artist_genre_by_mbid", "artist_genre_by_name"]:
        if not (lookup / f"{f}.parquet").is_file():
            sys.exit(f"{lookup / f}.parquet missing - run the 'lookup' step first")
    out.mkdir(parents=True, exist_ok=True)
    con = connect(out / ".duckdb_tmp")
    lk = lambda f: f"'{(lookup / f'{f}.parquet').as_posix()}'"
    con.execute(f"create table rec_g as select * from {lk('recording_genre')}")
    con.execute(f"create table art_mbid_g as select * from {lk('artist_genre_by_mbid')}")
    con.execute(f"create table art_name_g as select * from {lk('artist_genre_by_name')}")

    for y in years:
        src = (EXTRACT / f"year={y}" / "part-*.parquet").as_posix()
        dst = (out / f"user_artist_genre_{y}.csv").as_posix()
        con.execute(f"""
            copy (
                with l as (
                    select user_id, nullif(lower(trim(artist_name)), '') artist, recording_mbid, artist_mbid
                    from read_parquet('{src}', hive_partitioning = false)
                    where not coalesce(is_dup, false)
                )
                select l.user_id, l.artist, coalesce(r.genre, am.genre, an.genre) genre, count(*) listens
                from l
                left join rec_g r       on r.recording_mbid = l.recording_mbid
                left join art_mbid_g am on am.artist_mbid = l.artist_mbid
                left join art_name_g an on an.artist = l.artist
                where l.artist is not null
                group by all
                order by l.user_id, listens desc, l.artist
            ) to '{dst}' (header, delimiter ',')""")
        n, cov = con.execute(f"""select count(*), 100.0 * sum(listens) filter (where genre is not null) / sum(listens)
                                 from read_csv('{dst}')""").fetchone()
        log(f"{y}: {n:,} rows, {cov:.1f}% of listens with a genre -> {dst}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    a = sub.add_parser("lookup", help="build the genre lookup from the MusicBrainz tables (once)")
    a.add_argument("--mb", required=True, help="folder with the MusicBrainz dump tables (mbdump)")
    a.add_argument("--lookup", default=LOOKUP, type=Path, help=f"where to write the lookup (default {LOOKUP})")
    b = sub.add_parser("extract", help="write one user/artist/genre CSV per year")
    b.add_argument("years", nargs="*", help="YEAR, FROM TO, or all (default all)")
    b.add_argument("--lookup", default=LOOKUP, type=Path, help=f"folder with the lookup (default {LOOKUP})")
    b.add_argument("--out", default=OUT, type=Path, help=f"where to write the CSVs (default {OUT})")
    args = p.parse_args()

    if args.step == "lookup":
        build_lookup(args.mb, args.lookup)
    else:
        write_year_csvs(years_from(args.years), args.lookup, args.out)


if __name__ == "__main__":
    main()
