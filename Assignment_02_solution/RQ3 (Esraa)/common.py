"""Shared helper functions for the RQ3 notebooks (00-05).

Use in a notebook in this folder:
    from common import *

The settings (year, buckets, K, seed, ...) stay in the notebooks; the functions here only take them as
arguments. The first part holds the helpers every notebook uses, then one part per notebook (00 to 05).
"""
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples

OUT = Path(__file__).resolve().parent / "Processed Data"     # every notebook reads and saves its files here
NOT_FEATURES = ("user_id", "bucket", "n_listens")             # columns of the features file that are not features


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def listens_file(source, year, buckets, shared_file):
    """The listens table that 00 and 01 read.
    source = "shared": the file of the group's Pre-Processing.ipynb (OWNER = "Esraa") for the buckets shared_file;
    source = "own": my earlier preprocessing in Assignment 02/Esraa (not used here)."""
    if source == "own":
        path = (Path.cwd().parent / "Preprocessing" / "output" / "listens"
                / f"listens_{year}_buckets_{min(buckets):02d}_{max(buckets):02d}.parquet")
        old_name = path.with_name(f"listens_{year}.parquet")      # the name before the buckets were added: buckets 0-9 only
        if not path.exists() and old_name.exists() and list(buckets) == list(range(0, 10)):
            path = old_name
    elif source == "shared":
        path = OUT / f"listens_bucket_{shared_file[0]:02d}_{shared_file[1]:02d}_{year}.parquet"
    else:
        raise ValueError('source must be "own" or "shared"')
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: run the group's Pre-Processing.ipynb first "
                                f"(OWNER = \"Esraa\", YEARS = [{year}], SPLIT = range({shared_file[0]}, {shared_file[1] + 1}), "
                                f"DROP_MISSING_VALUES = [])")
    return path


def connect(memory_limit="4GB"):
    """A DuckDB connection with a memory limit; its temporary files go to Processed Data (which git ignores).
    Returns the connection and two helpers: run(sql) for statements that create something, q(sql) for a query as a table."""
    import duckdb
    con = duckdb.connect()

    def run(sql):
        """Run a SQL statement that creates something, and finish it completely."""
        con.execute(sql).fetchall()

    def q(sql):
        """Run a SQL query and return a pandas table."""
        return con.sql(sql).df()

    run(f"PRAGMA memory_limit='{memory_limit}'")
    run(f"PRAGMA temp_directory='{(OUT / 'tmp').as_posix()}'")
    return con, run, q


def features_file(year, first, last, clean=True):
    """The features file of 01_User_features for these buckets, or with clean=True the version
    without the users removed in 02_User_cleaning."""
    return OUT / f"user_features_{year}_buckets_{first:02d}_{last:02d}{'_clean' if clean else ''}.parquet"


# ---------------------------------------------------------------------------
# Features (01_User_features)
# ---------------------------------------------------------------------------

# The cleaned artist name, used by 00 and 01 (a DuckDB macro)
ARTIST_KEY_MACRO = r'''
CREATE OR REPLACE MACRO artist_key(name) AS
    trim(regexp_replace(                                                        -- 4. trim and collapse spaces
        regexp_replace(                                                         -- 3. remove punctuation
            lower(regexp_replace(name, '\s+(feat\.?|ft\.?|featuring)\s.*$', '', 'i')),   -- 1. cut at feat.  2. lowercase
            '[[:punct:]]+', '', 'g'),
        '\s+', ' ', 'g'))
'''


def entropy(counts):
    """Shannon entropy with the natural log of a list of counts: 0 = everything in one category."""
    total = sum(counts)
    return sum(c / total * math.log(total / c) for c in counts if c > 0)   # the same as -sum(p * ln(p))


# ---------------------------------------------------------------------------
# Cleaning and preparation (02-05)
# ---------------------------------------------------------------------------

def drop_missing(df, features, label):
    """Drop the users with an empty feature and say how many."""
    missing = df[features].isna().any(axis=1)
    print(f"{label}: {missing.sum()} of {len(df)} users with a missing feature ({missing.mean():.1%}), dropped")
    return df[~missing].reset_index(drop=True)


def make_prepare(features, ref, log_offset=0.01):
    """Learn the preparation on the users in ref (the development users): which features get ln(x + log_offset)
    (skew > 1, a long tail to the right) and the mean and standard deviation for the z-scores.
    Returns a function that prepares any users the same way; its .log_features lists the logged features."""
    r = ref.dropna(subset=features)
    skew = r[features].skew()
    log_features = list(skew[skew > 1].index)

    def logged(df):
        Z = df.dropna(subset=features)[features].copy()
        Z[log_features] = np.log(Z[log_features] + log_offset)
        return Z

    scaler = StandardScaler().fit(logged(r))

    def prepare(df):
        return pd.DataFrame(scaler.transform(logged(df)), columns=features, index=df.dropna(subset=features).index)

    prepare.log_features = log_features
    return prepare


# ---------------------------------------------------------------------------
# Clustering (03-05)
# ---------------------------------------------------------------------------

def kmeans(Z, k, seed=0):
    """k-means with 10 random starts and a fixed seed."""
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)


def shuffled_silhouette(Z, k, n_shuffles, rng, seed=0):
    """The shuffled baseline: shuffle every column on its own (keeps each feature's distribution, destroys the
    relations between features), run k-means with K = k and average the silhouette over n_shuffles copies."""
    scores = []
    for _ in range(n_shuffles):
        Zs = Z.apply(lambda col: rng.permutation(col.values))
        scores.append(silhouette_score(Zs, kmeans(Zs, k, seed).labels_))
    return np.mean(scores)


def silhouette_vs_baseline(Z, ks, n_shuffles, rng, seed=0):
    """Silhouette per K on the real users and on shuffled copies, and the gap between them."""
    rows = [{"K": k, "real": silhouette_score(Z, kmeans(Z, k, seed).labels_),
             "shuffled": shuffled_silhouette(Z, k, n_shuffles, rng, seed)} for k in ks]
    t = pd.DataFrame(rows).set_index("K")
    t["gap"] = t["real"] - t["shuffled"]
    return t.round(3)


def describe_result(method, setting, labels, X):
    """One row of the method comparison (03) for one clustering result on X (-1 = DBSCAN noise)."""
    labels = np.asarray(labels)
    grouped = labels != -1
    sizes = np.bincount(labels[grouped]) if grouped.any() else np.array([])
    n_groups = len(sizes)
    sil = silhouette_score(X[grouped], labels[grouped]) if n_groups >= 2 else np.nan
    smallest = sizes.min() / len(labels) if n_groups else 0
    noise = 1 - grouped.mean()
    return {"method": method, "setting": setting, "groups": n_groups,
            "silhouette": round(sil, 3) if n_groups >= 2 else np.nan,
            "smallest_group": f"{smallest:.0%}", "largest_group": f"{sizes.max() / len(labels):.0%}" if n_groups else "-",
            "noise": f"{noise:.0%}"}


# ---------------------------------------------------------------------------
# Listener types and plotting (00-05)
# ---------------------------------------------------------------------------

# The three listener types: one fixed name and colour, used in every chart of 03, 04 and 05
TYPE_COLORS = {"familiar listeners": "#1f77b4", "broad shufflers": "#ff7f0e", "album explorers": "#2ca02c"}
TYPE_ORDER = list(TYPE_COLORS)
HEATMAP = dict(annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-2, vmax=2, linewidths=1, linecolor="white",
               cbar_kws={"label": "standard deviations from the average user"})


def set_style():
    """White background with light gridlines, as in RQ2 and RQ4."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                         "grid.color": "#e8e8e8", "axes.titlesize": 13, "axes.titleweight": "bold"})


def name_types(centroids):
    """Names the K = 3 groups from their centroids (scaled features, one row per group): the group with the
    highest album_continuity = album explorers; of the other two, the lower artist_entropy = familiar listeners,
    the last one = broad shufflers. Returns {group number: name}. A name is a human choice, made once here."""
    if len(centroids) != 3:
        return {g: f"group {g}" for g in centroids.index}
    album = centroids["album_continuity"].idxmax()
    rest = centroids.drop(index=album)
    familiar = rest["artist_entropy"].idxmin()
    broad = rest.drop(index=familiar).index[0]
    return {album: "album explorers", familiar: "familiar listeners", broad: "broad shufflers"}


def type_sizes(labels, types):
    """The share of users per listener type, in the order of TYPE_ORDER, as text ("33% / 44% / 23%")."""
    share = pd.Series(labels).map(types).value_counts(normalize=True)
    return " / ".join(f"{share.get(t, 0):.0%}" for t in TYPE_ORDER)


def mark_k(ax, ks, values, k, label=None, offset=(12, 10)):
    """A red ring and a label on the chosen K, as in RQ4; whole numbers on the K axis."""
    v = dict(zip(ks, values))[k]
    ax.scatter([k], [v], s=220, facecolors="none", edgecolors="red", linewidths=2, zorder=5)
    ax.annotate(label or f"K = {k}", (k, v), xytext=offset, textcoords="offset points", color="red", fontweight="bold")
    ax.set_xticks(list(ks))


# ===========================================================================
# 00_EDA: one function per section; each prints its finding and returns it
# ===========================================================================

def eda_load(run, q, path, source, year, buckets):
    """One table `l` for the whole EDA: every listen with the gap to the user's previous listen and the previous song.
    Returns a one-row check table."""
    if source == "own":
        columns = "ts, user_id, bucket, track_name, artist_name, album, genre, song_id"
    else:
        columns = ("time_stamp AS ts, user_id, bucket, track_title AS track_name, artist_title AS artist_name, "
                   "album_title AS album, genre, lower(artist_title) || '|' || lower(track_title) AS song_id")
    bucket_list = ", ".join(str(b) for b in buckets)
    run(f"""CREATE OR REPLACE VIEW listens_input AS
            SELECT {columns} FROM read_parquet('{path.as_posix()}')
            WHERE bucket IN ({bucket_list}) AND year = {year}""")
    run(ARTIST_KEY_MACRO)         # the same cleaned artist name as in 01_User_features
    run("""
    CREATE OR REPLACE TABLE l AS
    SELECT *,
           artist_key(artist_name)                                              AS artist,
           nullif(lower(trim(album)), '')                                       AS album_key,
           ts - lag(ts) OVER (PARTITION BY user_id ORDER BY ts, song_id)        AS gap_s,
           lag(song_id) OVER (PARTITION BY user_id ORDER BY ts, song_id)        AS prev_song
    FROM listens_input
    """)
    return q("""
        SELECT count(*)                                                  AS listens,
               count(DISTINCT user_id)                                   AS users,
               list_sort(list(DISTINCT bucket))                          AS buckets,
               round(100 * avg((album_key IS NOT NULL)::INT), 1)         AS pct_with_album,
               round(100 * avg((genre IS NOT NULL)::INT), 1)             AS pct_with_genre,
               round(100 * avg((song_id NOT LIKE 'key:%')::INT), 1)      AS pct_matched_musicbrainz
        FROM l
    """)


def eda_data_finding(check, buckets, year):
    c = check.iloc[0]
    finding = (f"Data: {c.listens:,} listens from {c.users:,} users (buckets {buckets[0]}-{buckets[-1]}, {year}); "
               f"{c.pct_with_album}% have an album and {c.pct_with_genre}% a genre, so genre_entropy is measured "
               f"only on the listens with a genre, and all other features on all listens.")
    print(finding)
    return finding


def eda_listens_per_user(q, min_listens, year):
    """Listens per user: summary, skew and a histogram with the lower limit of the cohort rule."""
    per_user = q("SELECT user_id, count(*) AS n_listens FROM l GROUP BY user_id")
    print(per_user["n_listens"].describe().round(0))
    print(f"skew: {per_user['n_listens'].skew():.2f}")
    plt.figure(figsize=(8, 5))
    sns.histplot(data=per_user, x="n_listens", bins=40)
    plt.axvline(min_listens, color="red", linestyle="--", label=f"{min_listens:,} (lower limit)")
    plt.title(f"Listens per user, {year}")
    plt.xlabel("Listens in the year"); plt.ylabel("Number of users")
    plt.legend(); plt.show()
    return per_user


def eda_cohort_finding(per_user, min_listens, max_listens):
    kept = per_user["n_listens"].between(min_listens, max_listens)
    finding = (f"Listens per user: median {per_user['n_listens'].median():,.0f}, skew {per_user['n_listens'].skew():.2f} "
               f"(a long tail to the right). {kept.sum():,} of {len(per_user):,} users ({kept.mean():.0%}) have "
               f"{min_listens:,}-{max_listens:,} listens and are kept (the cohort rule).")
    print(finding)
    return finding


def eda_gaps(q, near_dup_seconds, session_gap_min, year):
    """The time between two listens of the same user: histogram (log scale) and the share per band."""
    gaps = q("SELECT gap_s, song_id = prev_song AS same_song FROM l WHERE gap_s IS NOT NULL")
    plt.figure(figsize=(9, 5))
    sns.histplot(x=gaps["gap_s"].clip(lower=1), bins=80, log_scale=True)
    for sec, label in [(near_dup_seconds, f"{near_dup_seconds} s"), (session_gap_min * 60, f"{session_gap_min} min")]:
        plt.axvline(sec, color="red", linestyle="--")
        plt.text(sec * 1.1, plt.ylim()[1] * 0.9, label, color="red")
    plt.title(f"Time between two listens of the same user, {year}")
    plt.xlabel("Seconds (log scale)"); plt.ylabel("Number of gaps")
    plt.show()
    bands = pd.cut(gaps["gap_s"], [-1, near_dup_seconds, 60, 600, session_gap_min * 60, np.inf],
                   labels=[f"0-{near_dup_seconds} s", f"{near_dup_seconds} s-1 min", "1-10 min",
                           f"10-{session_gap_min} min", f"over {session_gap_min} min"])
    print((bands.value_counts(normalize=True).sort_index() * 100).round(1).to_string())
    return gaps


def eda_repeats(gaps, near_dup_seconds, session_gap_min):
    """The same song twice in a row: how far apart. Returns the finding on gaps and repeats."""
    rep = gaps[gaps["same_song"] == True]
    share_fast = (rep["gap_s"] < near_dup_seconds).mean()
    print(f"same song twice in a row: {len(rep):,} times; {share_fast:.0%} of them less than {near_dup_seconds} s apart")
    plt.figure(figsize=(9, 4))
    sns.histplot(x=rep["gap_s"].clip(lower=1), bins=60, log_scale=True)
    plt.axvline(near_dup_seconds, color="red", linestyle="--")
    plt.title("Time between two listens of the same song in a row")
    plt.xlabel("Seconds (log scale)"); plt.ylabel("Number of repeats")
    plt.show()
    median_gap = gaps["gap_s"].median()
    over_gap = (gaps["gap_s"] > session_gap_min * 60).mean()
    finding = (f"Time between listens: the median gap is {median_gap / 60:.1f} minutes (about one song), and "
               f"{over_gap:.0%} of the gaps are longer than {session_gap_min} minutes, which supports a "
               f"{session_gap_min}-minute session break. {share_fast:.0%} of the back-to-back repeats come less than "
               f"{near_dup_seconds} s apart: listens recorded twice, removed before counting repeats.")
    print(finding)
    return finding


def eda_sessions(run, q, session_gap_min, year):
    """Cut every user's listens into sessions (a break over session_gap_min minutes starts a new one)."""
    run(f"""
    CREATE OR REPLACE TABLE sess AS
    SELECT user_id,
           sum((gap_s IS NULL OR gap_s > {session_gap_min * 60})::INT)
               OVER (PARTITION BY user_id ORDER BY ts, song_id ROWS UNBOUNDED PRECEDING) AS session_id
    FROM l
    """)
    sessions = q("SELECT user_id, session_id, count(*) AS n_listens FROM sess GROUP BY ALL")
    print(sessions["n_listens"].describe().round(1))
    plt.figure(figsize=(8, 5))
    sns.histplot(x=sessions["n_listens"].clip(upper=60), bins=60)
    plt.title(f"Listens per session (sessions over 60 shown at 60), {year}")
    plt.xlabel("Listens in the session"); plt.ylabel("Number of sessions")
    plt.show()
    return sessions


def eda_sessions_finding(sessions, per_user):
    user_sess = (sessions.groupby("user_id")["n_listens"].median().rename("median_session_listens").to_frame()
                 .join(per_user.set_index("user_id")))
    rho_sess = user_sess.corr(method="spearman").iloc[0, 1]
    single = (sessions["n_listens"] == 1).mean()
    finding = (f"Sessions: the median session has {sessions['n_listens'].median():.0f} listens, and {single:.0%} of the "
               f"sessions are a single listen. A user's median session length and their number of listens have a "
               f"Spearman correlation of {rho_sess:.2f}: "
               + ("session length partly measures how much someone listens, which is a caveat for median_session_listens."
                  if abs(rho_sess) > 0.5 else "session length is mostly not about how much someone listens."))
    print(finding)
    return finding


def eda_artists(q, year):
    """Different artists per user against the number of listens."""
    artists = q("""
        SELECT user_id, count(DISTINCT artist) AS n_artists, count(*) AS n_listens
        FROM l WHERE coalesce(artist, '') <> '' GROUP BY user_id
    """)
    rho_art = artists[["n_artists", "n_listens"]].corr(method="spearman").iloc[0, 1]
    print(artists[["n_artists"]].describe().round(0))
    print(f"Spearman between artists and listens: {rho_art:.2f}")
    plt.figure(figsize=(8, 5))
    sns.regplot(data=artists, x="n_listens", y="n_artists", ci=95, scatter_kws={"alpha": 0.4},
                line_kws={"color": "red", "label": "Regression line"})
    plt.legend()
    plt.title(f"Listens vs. number of different artists, {year}")
    plt.xlabel("Listens"); plt.ylabel("Different artists")
    plt.show()
    finding = (f"Artists per user: the median user plays {artists['n_artists'].median():,.0f} different artists, and the "
               f"number of artists has a Spearman correlation of {rho_art:.2f} with the number of listens"
               + (": a count of artists partly measures volume, so breadth is measured as an entropy on a fixed draw "
                  "of listens per user." if abs(rho_art) > 0.5 else "."))
    print(finding)
    return finding


def eda_artist_popularity(q, per_user, year):
    """How many users play each artist: the long tail, and the 2% niche limit."""
    audience = q("""
        SELECT artist, count(DISTINCT user_id) AS n_users, count(*) AS listens
        FROM l WHERE coalesce(artist, '') <> '' GROUP BY artist ORDER BY listens DESC
    """)
    n_users = per_user["user_id"].nunique()
    only_one = (audience["n_users"] == 1).mean()
    top10 = audience["listens"].head(10).sum() / audience["listens"].sum()
    under2 = audience.loc[audience["n_users"] < 0.02 * n_users, "listens"].sum() / audience["listens"].sum()
    print(f"{len(audience):,} different artists; {only_one:.0%} of them are played by only one user")
    print(f"the 10 most played artists cover {top10:.1%} of the listens")
    print(audience.head(10).to_string(index=False))
    per_count = audience["n_users"].value_counts().sort_index()      # how many artists have 1, 2, 3, ... users
    plt.figure(figsize=(8, 5))
    plt.plot(per_count.index, per_count.values, marker="o", markersize=3, linewidth=1)
    plt.xscale("log"); plt.yscale("log")
    plt.axvline(0.02 * n_users, color="red", linestyle="--", label=f"2% of the users = {0.02 * n_users:.0f} users (niche limit)")
    plt.title(f"Most artists are played by very few users, {year}")
    plt.xlabel("Number of users who play the artist (log scale)"); plt.ylabel("Number of artists (log scale)")
    plt.legend(); plt.show()
    finding = (f"Artist popularity: {len(audience):,} artists, {only_one:.0%} of them played by a single user, and the top 10 "
               f"artists cover only {top10:.1%} of the listens: a very long tail. Artists played by fewer than 2% of the "
               f"users get {under2:.0%} of all listens, so niche_share has room to differ between users.")
    print(finding)
    return finding


def eda_albums(q, session_gap_min):
    """Albums that are the song title (singles), and steps inside a session that stay on the same album."""
    return q(f"""
    WITH steps AS (
        SELECT album_key, lower(trim(track_name)) AS title, song_id, prev_song,
               lag(album_key) OVER (PARTITION BY user_id ORDER BY ts, song_id) AS prev_album,
               gap_s
        FROM l
    )
    SELECT round(100 * avg((album_key = title)::INT), 1)                                   AS pct_album_is_song_title,
           round(100 * avg((album_key = prev_album)::INT)
                 FILTER (WHERE gap_s <= {session_gap_min * 60} AND song_id <> prev_song
                         AND album_key <> title AND prev_album IS NOT NULL), 1)            AS pct_steps_same_album
    FROM steps
    """)


def eda_albums_finding(albums):
    a = albums.iloc[0]
    finding = (f"Albums: {a.pct_album_is_song_title}% of the listens have the song title as album name (singles), so "
               f"those albums are treated as unknown. Inside a session, {a.pct_steps_same_album}% of the steps go to a song "
               f"from the same album: album listening is a common way of listening, not a rare exception.")
    print(finding)
    return finding


def eda_genres(q, per_user, min_listens, max_listens, year):
    """The share of a kept user's listens that have a genre."""
    cov = q("""
        SELECT user_id, count(genre) AS tagged, round(count(genre) / count(*), 3) AS coverage
        FROM l GROUP BY user_id
    """).merge(per_user, on="user_id")
    cov_kept = cov[cov["n_listens"].between(min_listens, max_listens)]
    too_few = (cov_kept["tagged"] < 1000).mean()
    print(cov_kept[["coverage", "tagged"]].describe().round(2))
    plt.figure(figsize=(8, 5))
    sns.histplot(data=cov_kept, x="coverage", bins=40)
    plt.title(f"Share of a user's listens with a genre (kept users), {year}")
    plt.xlabel("Share of listens with a genre"); plt.ylabel("Number of users")
    plt.show()
    finding = (f"Genres: the median kept user has a genre on {cov_kept['coverage'].median():.0%} of their listens; "
               f"{too_few:.0%} of the kept users have fewer than 1,000 listens with a genre and get no genre_entropy.")
    print(finding)
    return finding


# ===========================================================================
# 01_User_features: the cleaning of the listens and one function per feature (DuckDB tables)
# ===========================================================================

def load_listens(run, con, path, source, year, buckets):
    """The view listens_input: the chosen buckets and year. Returns a one-row check table."""
    bucket_list = ", ".join(str(b) for b in buckets)
    if source == "own":
        columns = "ts, user_id, bucket, year, track_name, artist_name, album, genre, song_id"
    else:
        columns = ("time_stamp AS ts, user_id, bucket, year, track_title AS track_name, artist_title AS artist_name, "
                   "album_title AS album, genre, lower(artist_title) || '|' || lower(track_title) AS song_id")
    run(f"""CREATE OR REPLACE VIEW listens_input AS
            SELECT {columns} FROM read_parquet('{path.as_posix()}')
            WHERE bucket IN ({bucket_list}) AND year = {year}""")
    check = con.sql("""
        SELECT count(*) AS listens, count(DISTINCT user_id) AS users, list_sort(list(DISTINCT bucket)) AS buckets,
               round(100 * count(genre) / count(*), 1) AS pct_with_genre
        FROM listens_input
    """).df()
    if check.loc[0, "pct_with_genre"] == 100:
        print("WARNING: every listen has a genre, so the listens without a genre were dropped in the preprocessing. "
              "Run it again with DROP_MISSING_VALUES = [] (the sessions need ALL listens).")
    return check


def artist_key_examples(con):
    """The artist_key macro on a few names."""
    test = pd.DataFrame({"artist_name": ["Drake feat. Rihanna", "The Weeknd.", "  the  weeknd ", "Blümchen", "Wu-Tang Clan"]})
    con.register("test_names", test)
    return con.sql("SELECT artist_name, artist_key(artist_name) AS artist_key FROM test_names").df()


def drop_near_duplicates(run, con, near_dup_seconds):
    """listens_raw (with the previous song and the gap) and listens_clean (without the same song again
    within near_dup_seconds: one listen recorded twice)."""
    run(f"""
    CREATE OR REPLACE TABLE listens_raw AS
    SELECT *,
           lag(song_id) OVER w     AS prev_song,             -- the user's previous song
           ts - lag(ts) OVER w     AS gap_s                  -- seconds since the user's previous listen
    FROM listens_input
    WINDOW w AS (PARTITION BY user_id ORDER BY ts, song_id)
    """)
    run(f"""
    CREATE OR REPLACE TABLE listens_clean AS
    SELECT * EXCLUDE (prev_song, gap_s)
    FROM listens_raw
    WHERE NOT coalesce(song_id = prev_song AND gap_s < {near_dup_seconds}, false)    -- drop the near-duplicates
    """)
    return con.sql("""
        SELECT (SELECT count(*) FROM listens_raw)                                   AS listens_before,
               (SELECT count(*) FROM listens_raw) - (SELECT count(*) FROM listens_clean) AS near_duplicates_dropped,
               (SELECT count(*) FROM listens_clean)                                 AS listens_after
    """).df()


# Spoken content (podcasts, audiobooks, radio plays), everything lower case:
# words in the artist or album name
SPOKEN_NAME  = r"podcast|audiobook|audio book|hörbuch|hoerbuch|hörspiel|hoerspiel|lydbog|ljudbok|lydbok|luisterboek|livre audio|audiolibro|audiolivro"
# a chapter or episode number at the start of the title or after a dash: "Kapitel 12 - ...", "Episode 45", "... - Chapter 3"
SPOKEN_TITLE = r"(^|\s[-–:|]\s*)(chapter|kapitel|kapittel|chapitre|capítulo|capitulo|capitolo|hoofdstuk|rozdział|episode|épisode|ep\.|folge|afsnit|avsnitt|aflevering)\s*\d+"
# an episode number in the album name, as in German radio plays: "Folge 123: ..."
SPOKEN_ALBUM = r"(^|\s)(folge|episode|afsnit|avsnitt|aflevering)\s*\d+"
# ... counts only together with a numbered part in the title: "96 - Der Schrottkönig - Teil 01"
SPOKEN_PART  = r"(^|\s|-)(teil|part|del)\s*\d+"
# ... and never for a soundtrack ("The Idol Episode 4 (Music from the HBO Original Series)")
SOUNDTRACK   = r"music from|soundtrack|original score"


def drop_spoken(run, con):
    """Drop podcasts and audiobooks from listens_clean (the macro is_spoken). Returns the artists with the most
    spoken listens, to check by eye."""
    run(f"""
    CREATE OR REPLACE MACRO is_spoken(artist, album, track) AS
           regexp_matches(lower(coalesce(artist, '') || ' | ' || coalesce(album, '')), '{SPOKEN_NAME}')
        OR regexp_matches(lower(coalesce(track, '')), '{SPOKEN_TITLE}')
        OR (    regexp_matches(lower(coalesce(album, '')), '{SPOKEN_ALBUM}')
            AND regexp_matches(lower(coalesce(track, '')), '{SPOKEN_PART}')
            AND NOT regexp_matches(lower(coalesce(album, '')), '{SOUNDTRACK}'))
    """)
    spoken = con.sql("""
        SELECT artist_name, count(*) AS listens, count(DISTINCT user_id) AS users,
               any_value(album) AS example_album, any_value(track_name) AS example_title
        FROM listens_clean
        WHERE is_spoken(artist_name, album, track_name)
        GROUP BY artist_name
        ORDER BY listens DESC
    """).df()
    n_before = con.execute("SELECT count(*) FROM listens_clean").fetchall()[0][0]
    run("""
    CREATE OR REPLACE TABLE listens_music AS
    SELECT * FROM listens_clean WHERE NOT is_spoken(artist_name, album, track_name)
    """)
    run("DROP TABLE listens_clean")
    run("ALTER TABLE listens_music RENAME TO listens_clean")
    n_spoken = n_before - con.execute("SELECT count(*) FROM listens_clean").fetchall()[0][0]
    per_user = con.sql("""
        SELECT user_id, avg(is_spoken(artist_name, album, track_name)::INT) AS spoken_share
        FROM listens_raw GROUP BY user_id
    """).df()
    print(f"podcasts and audiobooks dropped: {n_spoken:,} of {n_before:,} listens ({n_spoken / n_before:.2%}), "
          f"from {spoken['artist_name'].nunique():,} artists")
    print(f"users with any spoken listens: {(per_user['spoken_share'] > 0).mean():.0%}, "
          f"with more than 10% of their listens spoken: {(per_user['spoken_share'] > 0.10).sum()}")
    return spoken


def keep_cohort(run, con, min_listens, max_listens):
    """kept_users (the cohort rule) and listens (only their listens)."""
    run(f"""
    CREATE OR REPLACE TABLE kept_users AS
    SELECT user_id, any_value(bucket) AS bucket, count(*) AS n_listens
    FROM listens_clean
    GROUP BY user_id
    HAVING count(*) BETWEEN {min_listens} AND {max_listens}
    """)
    run("""
    CREATE OR REPLACE TABLE listens AS
    SELECT * FROM listens_clean WHERE user_id IN (SELECT user_id FROM kept_users)
    """)
    return con.sql("""
        SELECT (SELECT count(DISTINCT user_id) FROM listens_clean) AS users_in_data,
               (SELECT count(*) FROM kept_users)                    AS users_kept,
               (SELECT count(*) FROM listens)                       AS listens_kept
    """).df()


def make_sessions(run, con, session_gap_min):
    """The table sessions: every listen with its session number (a break over session_gap_min minutes = a new session)."""
    run(f"""
    CREATE OR REPLACE TABLE sessions AS
    WITH l AS (
        SELECT user_id, ts, song_id, track_name,
               artist_key(artist_name)              AS artist,
               nullif(lower(trim(album)), '')       AS album,
               ts - lag(ts) OVER (PARTITION BY user_id ORDER BY ts, song_id) AS gap_s      -- seconds since the previous listen
        FROM listens
    )
    SELECT * EXCLUDE (gap_s),
           sum((gap_s IS NULL OR gap_s > {session_gap_min * 60})::INT)                     -- 1 at every session start ...
               OVER (PARTITION BY user_id ORDER BY ts, song_id ROWS UNBOUNDED PRECEDING) AS session_id   -- ... counted up = session number
    FROM l
    """)
    return con.sql("""
        SELECT count(*) AS listens, count(DISTINCT (user_id, session_id)) AS sessions,
               round(count(*) / count(DISTINCT (user_id, session_id)), 1) AS listens_per_session
        FROM sessions
    """).df()


def first_rows(con, table):
    """The first 5 users of a feature table."""
    return con.sql(f"SELECT * FROM {table} ORDER BY user_id LIMIT 5").df()


def feature_new_artist_share(run, con, year, n_draw):
    """exploration.new_artist_share: of n_draw random listens in the second half-year, the share of artists that
    were not among n_draw random listens of the first half-year."""
    half = int(pd.Timestamp(f"{year}-07-01", tz="UTC").timestamp())        # 1 July, as seconds (like ts)
    run(f"""
    CREATE OR REPLACE TABLE exploration AS
    WITH base AS (
        SELECT user_id, artist_key(artist_name) AS artist,
               ts >= {half} AS second_half,
               count(*)     OVER (PARTITION BY user_id, ts >= {half})                           AS n_half,
               row_number() OVER (PARTITION BY user_id, ts >= {half} ORDER BY hash(ts, song_id)) AS draw
        FROM listens
        WHERE coalesce(artist_key(artist_name), '') <> ''                 -- a listen without an artist cannot be compared
    ),
    enough AS (                                                            -- users with a full draw in both halves
        SELECT user_id FROM base GROUP BY user_id HAVING min(n_half) >= {n_draw} AND count(DISTINCT second_half) = 2
    ),
    history AS (SELECT DISTINCT user_id, artist FROM base WHERE NOT second_half AND draw <= {n_draw}),
    later   AS (SELECT user_id, artist       FROM base WHERE second_half     AND draw <= {n_draw})
    SELECT k.user_id,
           avg((h.artist IS NULL)::INT) AS new_artist_share                -- 1 = artist not in the history, 0 = known
    FROM kept_users k
    JOIN enough e USING (user_id)
    JOIN later l  USING (user_id)
    LEFT JOIN history h ON h.user_id = l.user_id AND h.artist = l.artist
    GROUP BY k.user_id
    """)
    return first_rows(con, "exploration")


def feature_back_to_back_repeat(run, con):
    """repetition.back_to_back_repeat: the share of steps inside a session that play the same song again."""
    run("""
    CREATE OR REPLACE TABLE repetition AS
    WITH steps AS (
        SELECT user_id, song_id,
               lag(song_id) OVER (PARTITION BY user_id, session_id ORDER BY ts, song_id) AS prev_song
        FROM sessions
    )
    SELECT user_id, avg((song_id = prev_song)::INT) AS back_to_back_repeat
    FROM steps
    WHERE prev_song IS NOT NULL                -- only steps: the first listen of a session has no step
    GROUP BY user_id
    """)
    return first_rows(con, "repetition")


def entropy_examples():
    """Entropy and the effective number of artists (e^H) for a few made-up users."""
    toy = {
        "only one artist":          [100],
        "4 artists, evenly":        [25, 25, 25, 25],
        "4 artists, one dominates": [85, 5, 5, 5],
        "100 artists, evenly":      [1] * 100,
    }
    return pd.DataFrame({"entropy": [round(entropy(v), 2) for v in toy.values()],
                         "effective artists": [round(math.exp(entropy(v)), 1) for v in toy.values()]}, index=toy.keys())


def feature_artist_entropy(run, con, n_draw):
    """breadth.artist_entropy: the entropy of the artists in n_draw random listens per user."""
    run(f"""
    CREATE OR REPLACE TABLE breadth AS
    WITH base AS (
        SELECT user_id, artist_key(artist_name) AS artist,
               row_number() OVER (PARTITION BY user_id ORDER BY hash(ts, song_id)) AS draw    -- place in the draw order
        FROM listens
        WHERE coalesce(artist_key(artist_name), '') <> ''
    ),
    counts AS (SELECT user_id, artist, count(*) AS n FROM base WHERE draw <= {n_draw} GROUP BY ALL),
    shares AS (SELECT *, n / sum(n) OVER (PARTITION BY user_id) AS p FROM counts)
    SELECT user_id, -sum(p * ln(p)) AS artist_entropy
    FROM shares GROUP BY user_id
    """)
    return first_rows(con, "breadth")


def feature_genre_entropy(run, con, n_draw):
    """genre_breadth.genre_entropy: the entropy of the genres in n_draw random listens with a genre per user
    (users with fewer listens with a genre get none)."""
    run(f"""
    CREATE OR REPLACE TABLE genre_breadth AS
    WITH base AS (
        SELECT user_id, genre,
               count(*)     OVER (PARTITION BY user_id)                             AS n_tagged,   -- listens with a genre
               row_number() OVER (PARTITION BY user_id ORDER BY hash(ts, song_id)) AS draw
        FROM listens
        WHERE genre IS NOT NULL AND trim(genre) <> ''                              -- only listens that have a genre
    ),
    counts AS (SELECT user_id, genre, count(*) AS n FROM base
               WHERE n_tagged >= {n_draw} AND draw <= {n_draw} GROUP BY ALL),
    shares AS (SELECT *, n / sum(n) OVER (PARTITION BY user_id) AS p FROM counts)
    SELECT user_id, -sum(p * ln(p)) AS genre_entropy
    FROM shares GROUP BY user_id
    """)
    return first_rows(con, "genre_breadth")


def niche_table(con, max_share):
    """One row per user: the share of their listens that go to artists played by fewer than max_share of the users."""
    n_users = con.execute("SELECT count(*) FROM kept_users").fetchall()[0][0]
    return con.sql(f"""
        SELECT l.user_id, avg((a.n_users < {max_share * n_users})::INT) AS niche_share   -- 1 = niche listen; the average = the share
        FROM listens l
        JOIN artist_audience a ON a.artist = artist_key(l.artist_name)
        GROUP BY l.user_id
    """)


def feature_niche_share(run, con, max_share):
    """mainstream.niche_share, with an artist niche when fewer than max_share of the users played it."""
    run("""
    CREATE OR REPLACE TABLE artist_audience AS
    SELECT artist_key(artist_name) AS artist, count(DISTINCT user_id) AS n_users     -- how many users played the artist
    FROM listens
    WHERE coalesce(artist_key(artist_name), '') <> ''
    GROUP BY ALL
    """)
    n_users = con.execute("SELECT count(*) FROM kept_users").fetchall()[0][0]
    run(f"CREATE OR REPLACE TABLE mainstream AS {niche_table(con, max_share).sql_query()}")
    print(f"{n_users:,} users: an artist is niche with fewer than {max_share * n_users:.0f} listeners")
    return first_rows(con, "mainstream")


def compare_niche_limits(con, other_share):
    """niche_share with the 2% limit against another limit."""
    both = (con.sql("SELECT * FROM mainstream").df()
            .merge(niche_table(con, other_share).df().rename(columns={"niche_share": "niche_share_5pct"}), on="user_id"))
    print(both[["niche_share", "niche_share_5pct"]].describe().round(2))
    print(f"\nSpearman between 2% and 5%: {both['niche_share'].corr(both['niche_share_5pct'], method='spearman'):.2f}")


def feature_listening_mode(run, con, min_album_steps):
    """listening_mode.album_continuity and same_artist_other_album: steps inside a session to a song of the same
    album, or of the same artist but another album (without repeats, singles as unknown album,
    at least min_album_steps steps with both albums known)."""
    run(f"""
    CREATE OR REPLACE TABLE listening_mode AS
    WITH s AS (
        SELECT *, lag(song_id) OVER (PARTITION BY user_id, session_id ORDER BY ts, song_id) AS prev_song
        FROM sessions
    ),
    no_repeat AS (                                                                  -- rule 1: leave out repeats
        SELECT *, CASE WHEN album = lower(trim(track_name)) THEN NULL ELSE album END AS album_known   -- rule 2
        FROM s
        WHERE prev_song IS NULL OR prev_song <> song_id
    ),
    steps AS (
        SELECT user_id, artist, album_known AS album,
               lag(artist)      OVER w AS prev_artist,
               lag(album_known) OVER w AS prev_album
        FROM no_repeat
        WINDOW w AS (PARTITION BY user_id, session_id ORDER BY ts, song_id)
    )
    SELECT user_id,
           CASE WHEN count(*) >= {min_album_steps}                                  -- rule 3
                THEN avg((album = prev_album)::INT) END                                    AS album_continuity,
           CASE WHEN count(*) >= {min_album_steps}
                THEN avg((artist = prev_artist AND album <> prev_album)::INT) END          AS same_artist_other_album
    FROM steps
    WHERE album IS NOT NULL AND prev_album IS NOT NULL                              -- rule 3: both albums known
    GROUP BY user_id
    """)
    return first_rows(con, "listening_mode")


def feature_session_shape(run, con):
    """session_shape.median_session_listens: the median number of listens in a user's sessions."""
    run("""
    CREATE OR REPLACE TABLE session_shape AS
    WITH per_session AS (
        SELECT user_id, session_id, count(*) AS n_listens FROM sessions GROUP BY ALL
    )
    SELECT user_id, median(n_listens) AS median_session_listens
    FROM per_session GROUP BY user_id
    """)
    return first_rows(con, "session_shape")


FEATURE_TABLES = ["exploration", "repetition", "breadth", "genre_breadth", "mainstream", "listening_mode", "session_shape"]


def collect_features(con, buckets):
    """One row per kept user with every feature. Returns the table and the feature names."""
    users = con.sql("SELECT * FROM kept_users ORDER BY user_id").df()
    for table in FEATURE_TABLES:
        users = users.merge(con.sql(f"SELECT * FROM {table}").df(), on="user_id", how="left")
    features = [c for c in users.columns if c not in NOT_FEATURES]
    print(f"buckets {buckets[0]}-{buckets[-1]}: {len(users):,} users, {len(features)} features: {features}")
    return users, features


def feature_checks(users, features):
    """Per feature: missing users, Spearman with the number of listens (a volume proxy?) and skew, with flags."""
    rows = []
    for f in features:
        rows.append({
            "feature":           f,
            "pct_users_missing": round(100 * users[f].isna().mean(), 1),
            "rho_volume":        round(users[f].corr(users["n_listens"], method="spearman"), 2),
            "skew":              round(users[f].skew(), 2),
        })
    checks = pd.DataFrame(rows).set_index("feature")
    checks["flags"] = [", ".join(flag for flag, bad in [
                            ("missing > 2%", r.pct_users_missing > 2),
                            ("volume proxy", abs(r.rho_volume) > 0.5),
                            ("skewed",       abs(r.skew) > 1)] if bad)
                       for r in checks.itertuples()]
    return checks


def feature_correlations(users, features):
    """Redundancy: the Spearman correlation between the features; pairs above 0.8 are printed."""
    corr = users[features].corr(method="spearman").round(2)
    high = [(a, b, corr.loc[a, b]) for i, a in enumerate(features) for b in features[i + 1:] if abs(corr.loc[a, b]) > 0.8]
    print("pairs with abs(rho) > 0.8:", high if high else "none")
    return corr


def save_features(users, year, buckets):
    name = f"user_features_{year}_buckets_{buckets[0]:02d}_{buckets[-1]:02d}"
    users.to_parquet(OUT / f"{name}.parquet", index=False)
    users.to_csv(OUT / f"{name}.csv", index=False)
    print("saved:", f"{name}.parquet", "and", f"{name}.csv", f"({len(users):,} users)")


def make_quality(run, con, near_dup_seconds, nonstop_hours, year, buckets):
    """Data-quality features per kept user (for 02_User_cleaning), saved. Returns the table and the feature names."""
    run(f"""
    CREATE OR REPLACE TABLE quality AS
    WITH raw AS (
        SELECT *, to_timestamp(ts) AS t
        FROM listens_raw WHERE user_id IN (SELECT user_id FROM kept_users)
    ),
    per_user AS (
        SELECT user_id,
               avg(coalesce(song_id = prev_song AND gap_s < {near_dup_seconds}, false)::INT) AS near_dup_share,
               avg((gap_s < 30)::INT)             AS short_gap_share        -- a gap shorter than any song (bulk imports included)
        FROM raw GROUP BY user_id
    ),
    per_day AS (
        SELECT user_id, CAST(t AS DATE) AS day, count(*) AS n, count(DISTINCT hour(t)) AS hours
        FROM raw GROUP BY ALL
    ),
    days AS (
        SELECT user_id, max(n) AS max_per_day,
               avg((hours >= {nonstop_hours})::INT) AS nonstop_day_share
        FROM per_day GROUP BY user_id
    ),
    longest AS (
        SELECT user_id, max(dur) / 3600.0 AS longest_session_hours
        FROM (SELECT user_id, session_id, max(ts) - min(ts) AS dur FROM sessions GROUP BY ALL)
        GROUP BY user_id
    )
    SELECT * FROM per_user JOIN days USING (user_id) JOIN longest USING (user_id)
    """)
    quality = con.sql("""SELECT k.user_id, k.bucket, k.n_listens, q.* EXCLUDE (user_id)
                         FROM kept_users k LEFT JOIN quality q USING (user_id) ORDER BY user_id""").df()
    quality_features = [c for c in quality.columns if c not in NOT_FEATURES]
    qname = f"user_quality_{year}_buckets_{buckets[0]:02d}_{buckets[-1]:02d}"
    quality.to_parquet(OUT / f"{qname}.parquet", index=False)
    quality.to_csv(OUT / f"{qname}.csv", index=False)
    print(f"saved: {qname}.parquet and .csv ({len(quality):,} users, {len(quality_features)} quality features)")
    return quality, quality_features


# ===========================================================================
# 02_User_cleaning: three rules remove users with impossible data
# ===========================================================================

RULES = ["too_many_per_day", "too_long_session", "nonstop_days"]


def load_for_cleaning(year, buckets):
    """The features and the data-quality features of 01_User_features."""
    tag = f"{year}_buckets_{buckets[0]:02d}_{buckets[1]:02d}"
    users = pd.read_parquet(OUT / f"user_features_{tag}.parquet")
    quality = pd.read_parquet(OUT / f"user_quality_{tag}.parquet")
    quality_features = [c for c in quality.columns if c not in NOT_FEATURES]
    print(f"{len(users):,} users, quality features: {quality_features}")
    return users, quality, quality_features


def apply_rules(quality, max_per_day, max_session_hours, max_nonstop_share):
    """One row per user: which rule is true, removed (any rule) and the reason."""
    rules = pd.DataFrame({
        "user_id":   quality["user_id"],
        "too_many_per_day": quality["max_per_day"] > max_per_day,
        "too_long_session": quality["longest_session_hours"] > max_session_hours,
        "nonstop_days":     quality["nonstop_day_share"] > max_nonstop_share,
    })
    rules["removed"] = rules[RULES].any(axis=1)
    rules["reason"] = rules[RULES].apply(lambda r: ", ".join(name for name in RULES if r[name]), axis=1)
    print(f"more than {max_per_day:,} listens on one day:          {rules['too_many_per_day'].sum()} users")
    print(f"a session longer than {max_session_hours} hours:              {rules['too_long_session'].sum()} users")
    print(f"20+ hours a day on more than {max_nonstop_share:.0%} of the days:   {rules['nonstop_days'].sum()} users")
    print(f"\nremoved: {rules['removed'].sum()} of {len(rules)} users ({rules['removed'].mean():.1%})")
    return rules


def removed_users(rules, quality, quality_features):
    """The removed users with their quality features, next to the median of all users."""
    removed = rules.loc[rules["removed"], ["user_id", "reason"]].merge(quality, on="user_id")
    print("median of all users:", quality[quality_features + ["n_listens"]].median().round(3).to_dict())
    return removed.sort_values("max_per_day", ascending=False).round(3)


def save_cleaning(users, rules, year, buckets):
    """The rules per user, and the features without the removed users (the _clean file)."""
    tag = f"{year}_buckets_{buckets[0]:02d}_{buckets[1]:02d}"
    rules.to_csv(OUT / f"user_cleaning_{tag}.csv", index=False)
    clean = users[~users["user_id"].isin(rules.loc[rules["removed"], "user_id"])]
    clean.to_parquet(OUT / f"user_features_{tag}_clean.parquet", index=False)
    clean.to_csv(OUT / f"user_features_{tag}_clean.csv", index=False)
    print(f"saved user_cleaning_{tag}.csv ({len(rules):,} users, {rules['removed'].sum()} removed)")
    print(f"saved user_features_{tag}_clean.parquet and .csv ({len(clean):,} users)")


# ===========================================================================
# 03_Clustering: the starting model on all 7 features
# ===========================================================================

def load_users(year, buckets, clean, drop_features):
    """The features of 01 (with clean: without the users removed in 02). Returns the users, the features used
    and the file-name ending for the left-out features."""
    users = pd.read_parquet(features_file(year, *buckets, clean=clean))
    features = [c for c in users.columns if c not in NOT_FEATURES and c not in drop_features]
    print(f"{'without' if clean else 'with'} the users removed in 02_User_cleaning (CLEAN = {clean})")
    print(f"{len(users):,} users (buckets {sorted(int(b) for b in users['bucket'].unique())}), {len(features)} features used: {features}")
    if drop_features:
        print(f"left out: {drop_features}")
    suffix = "".join(f"_no_{f}" for f in drop_features)    # added to every saved file name, so both versions are kept
    return users, features, suffix


def prepare_users(users, features, log_offset):
    """The log for the features with a long tail to the right, then z-scores (make_prepare). Prints which features
    get the log and their skew afterwards."""
    prepare = make_prepare(features, users, log_offset)
    print(f"log for: {prepare.log_features}")
    X = prepare(users)
    print("skew after the log:", X[prepare.log_features].skew().round(2).to_dict())
    return X


def plot_correlations(users, features, year):
    """Spearman correlation between the features as a heatmap; pairs above 0.8 are printed."""
    corr = users[features].corr(method="spearman")
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", annot_kws={"size": 9}, cmap="RdBu_r", vmin=-1, vmax=1,
                linewidths=1, linecolor="white", cbar_kws={"label": "Spearman correlation"})
    plt.title(f"Correlation between the features (Spearman), {year}")
    plt.tight_layout()
    plt.show()
    high = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(features) for b in features[i + 1:] if abs(corr.loc[a, b]) > 0.8]
    print("pairs above 0.8:", high if high else "none")


def choose_k(X, k_range, k, seed):
    """Elbow (inertia) and silhouette per K. k = None: the K with the highest silhouette.
    Returns the silhouette per K and the K used."""
    inertia, silhouette = [], []
    for kk in k_range:
        model = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(X)
        inertia.append(model.inertia_)
        silhouette.append(silhouette_score(X, model.labels_))
        print(f"K = {kk}: inertia {model.inertia_:.1f}, silhouette {silhouette[-1]:.3f}")
    best_k = list(k_range)[int(np.argmax(silhouette))]
    if k is None:
        k = best_k
    print(f"\nK used: {k} (highest silhouette at K = {best_k})")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(list(k_range), inertia, marker="o")
    mark_k(axes[0], list(k_range), inertia, k, f"K used = {k}")
    axes[0].set_title("Elbow: inertia (WCSS) per K"); axes[0].set_xlabel("Number of clusters K"); axes[0].set_ylabel("Inertia (WCSS)")
    axes[1].plot(list(k_range), silhouette, marker="o")
    mark_k(axes[1], list(k_range), silhouette, k, f"K used = {k}")
    axes[1].set_title(f"Silhouette per K (highest at K = {best_k})"); axes[1].set_xlabel("Number of clusters K"); axes[1].set_ylabel("Silhouette score")
    plt.tight_layout()
    plt.show()
    return silhouette, k


def compare_methods(X, compare_k, dbscan_eps, min_pts, seed):
    """k-means, hierarchical clustering (single, complete, average linkage) and DBSCAN, one row per result."""
    rows = []
    for k in compare_k:
        rows.append(describe_result("k-means", f"K = {k}", KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X), X))
        for link in ["single", "complete", "average"]:
            rows.append(describe_result(f"hierarchical, {link}", f"K = {k}",
                                        AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X), X))
    for eps in dbscan_eps:
        rows.append(describe_result("DBSCAN", f"eps = {eps}, MinPts = {min_pts}", DBSCAN(eps=eps, min_samples=min_pts).fit_predict(X), X))
    return pd.DataFrame(rows)


def plot_method_comparison(comparison):
    """The silhouette per K for the four methods with a K. Returns the 10 highest silhouettes."""
    plt.figure(figsize=(9, 5))
    for method, part in comparison[comparison["method"] != "DBSCAN"].groupby("method", sort=False):
        ks = [int(s.split("= ")[1]) for s in part["setting"]]
        plt.plot(ks, part["silhouette"], marker="o", label=method)
    plt.title("Silhouette per K and method")
    plt.xlabel("Number of clusters K"); plt.ylabel("Silhouette score"); plt.legend()
    plt.tight_layout(); plt.show()
    return comparison.sort_values("silhouette", ascending=False).head(10)


def baseline_table(X, silhouette, k_range, k, n_shuffles, seed, path):
    """The silhouette of the real users against shuffled copies, per K, as a chart and a table (saved to path)."""
    rng = np.random.default_rng(seed)
    shuffled_sil = [shuffled_silhouette(X, kk, n_shuffles, rng, seed) for kk in k_range]
    baseline = pd.DataFrame({"real data": silhouette, "shuffled data (baseline)": shuffled_sil}, index=list(k_range)).round(3)
    baseline.index.name = "K"
    baseline["difference"] = (baseline["real data"] - baseline["shuffled data (baseline)"]).round(3)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(list(k_range), silhouette, marker="o", label="real data")
    ax.plot(list(k_range), shuffled_sil, marker="o", linestyle="--", color="grey", label="shuffled data (baseline)")
    mark_k(ax, list(k_range), silhouette, k, f"K used = {k}")
    ax.set_title("Silhouette: real data vs. the shuffled baseline")
    ax.set_xlabel("Number of clusters K"); ax.set_ylabel("Silhouette score"); ax.legend()
    plt.tight_layout(); plt.show()
    d = baseline.loc[k, "difference"]
    print(f"At K = {k}: real {baseline.loc[k, 'real data']:.3f} vs baseline {baseline.loc[k, 'shuffled data (baseline)']:.3f} "
          f"(difference {d:+.3f}): " + ("more structure than chance." if d > 0.02 else "hardly more structure than chance."))
    baseline.to_csv(path)
    return baseline


def type_order(types, groups):
    """The groups in the order of TYPE_ORDER (other names after them)."""
    return sorted(groups, key=lambda g: TYPE_ORDER.index(types[g]) if types[g] in TYPE_ORDER else g)


def fit_groups(X, users, k, seed):
    """k-means with K = k; adds users["group"], names the types and draws the centroids as a heatmap.
    Returns the model, the type names and the group sizes."""
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    users["group"] = km.labels_
    centroids = X.groupby(users["group"]).mean()                  # average scaled feature per group = the centroids
    types = name_types(centroids)                                 # {group number: listener type}
    sizes = users["group"].value_counts().sort_index()
    print(pd.DataFrame({"type": pd.Series(types), "users": sizes, "share": (sizes / len(users)).round(2)}))
    order = type_order(types, centroids.index)
    profile = centroids.loc[order]
    profile.index = [f"{types[g]} (n={sizes[g]}, {sizes[g] / len(users):.0%})" for g in order]
    plt.figure(figsize=(13, 2.2 + 0.8 * k))
    sns.heatmap(profile, annot_kws={"size": 11}, **HEATMAP)
    plt.title("What each listener type does: cluster centres (0 = the average user)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()
    return km, types, sizes


def group_medians(users, features):
    """The median per group on the original scale, and for comparison all users."""
    medians = users.groupby("group")[features].median()
    medians.loc["all users"] = users[features].median()
    return medians.round(3)


def groups_in_words(X, users, types, sizes):
    """The two highest and the two lowest features of each group (scaled), as words."""
    for g, row in X.groupby(users["group"]).mean().iterrows():
        high = ", ".join(f"{f} (+{v:.1f})" for f, v in row.nlargest(2).items() if v > 0.3)
        low  = ", ".join(f"{f} ({v:.1f})"  for f, v in row.nsmallest(2).items() if v < -0.3)
        print(f"group {g}, {types[g]} (n={sizes[g]}): high: {high or '-'} | low: {low or '-'}")


def silhouette_per_group(X, users):
    """The silhouette of every user (users["silhouette"]), averaged per group, and the share below 0."""
    users["silhouette"] = silhouette_samples(X, users["group"])
    distinct = users.groupby("group")["silhouette"].agg(users="size", mean="mean",
                                                         negative=lambda s: (s < 0).mean()).round(2)
    print(f"overall silhouette: {users['silhouette'].mean():.3f}")
    return distinct


def seed_stability(X, k, seeds):
    """The same k-means with other seeds: inertia, silhouette and cluster sizes."""
    rows = []
    for s in seeds:
        km = KMeans(n_clusters=k, n_init=10, random_state=s).fit(X)
        rows.append({"seed": s, "inertia (WCSS)": round(km.inertia_, 1),
                     "silhouette": round(silhouette_score(X, km.labels_), 3),
                     "cluster sizes": " / ".join(f"{x:.0%}" for x in sorted(np.bincount(km.labels_) / len(X)))})
    return pd.DataFrame(rows).set_index("seed")


def save_both(df, name, what="users"):
    """Save a table as parquet and csv in Processed Data."""
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"saved {name}.parquet and .csv ({len(df):,} {what})")


# ===========================================================================
# 04_Validation: the 7-feature model on the validation users
# ===========================================================================

def load_dev_val(year, dev_buckets, val_buckets, clean, drop_features):
    """The development and the validation users (no user in both). Returns both, the features and the file-name ending."""
    for b in (dev_buckets, val_buckets):
        if not features_file(year, *b, clean=clean).exists():
            raise FileNotFoundError(f"{features_file(year, *b, clean=clean).name} does not exist: run the group's Pre-Processing.ipynb, 01_User_features "
                                    f"and 02_User_cleaning for buckets {b[0]}-{b[1]} first (see the text above)")
    dev = pd.read_parquet(features_file(year, *dev_buckets, clean=clean))
    val = pd.read_parquet(features_file(year, *val_buckets, clean=clean))
    features = [c for c in dev.columns if c not in NOT_FEATURES and c not in drop_features]
    suffix = "".join(f"_no_{f}" for f in drop_features)    # the same file-name ending as in 03_Clustering
    overlap = set(dev["user_id"]) & set(val["user_id"])
    assert not overlap, f"{len(overlap)} users are in both sets: the validation users must be other users"
    print(f"development users: {len(dev):,} (buckets {dev_buckets[0]}-{dev_buckets[1]})")
    print(f"validation users:  {len(val):,} (buckets {val_buckets[0]}-{val_buckets[1]}), no user in both")
    print(f"{len(features)} features: {features}")
    return dev, val, features, suffix


def check_same_groups(dev, path):
    """Are the development groups the same as the ones 03_Clustering saved?"""
    if path.exists():
        old = pd.read_parquet(path)[["user_id", "group"]].merge(dev[["user_id", "group"]], on="user_id", suffixes=("_03", "_here"))
        print("same groups as saved by 03_Clustering:", "yes" if (old["group_03"] == old["group_here"]).all() else "NO, run 03_Clustering again")
    else:
        print(f"{path.name} not found: run 03_Clustering first to compare")


def dev_model_on_val(km, X_dev, X_val, dev, val):
    """Every validation user in the group with the nearest development centroid (val["dev_group"]).
    Returns the group sizes of both sets and the two silhouettes."""
    val["dev_group"] = km.predict(X_val)
    sil_dev = silhouette_score(X_dev, dev["group"])
    sil_val_dev = silhouette_score(X_val, val["dev_group"])
    sizes = pd.DataFrame({
        "development users": dev["group"].value_counts(normalize=True).sort_index(),
        "validation users (development model)": val["dev_group"].value_counts(normalize=True).sort_index(),
    }).fillna(0)
    sizes.index.name = "group"
    print(f"silhouette, development users:                     {sil_dev:.3f}")
    print(f"silhouette, validation users in the development groups: {sil_val_dev:.3f}\n")
    return sizes, sil_dev, sil_val_dev


def as_percent(table):
    return (table * 100).round(0).astype(int).astype(str) + "%"


def validation_k_curve(X_val, k_range, k, seed, n_shuffles=5):
    """k-means on the validation users alone: silhouette per K against shuffled copies, as a chart and a table."""
    rng = np.random.default_rng(seed)
    rows = []
    for kk in k_range:
        real = silhouette_score(X_val, KMeans(n_clusters=kk, n_init=10, random_state=seed).fit_predict(X_val))
        shuffled = np.mean([silhouette_score(Xs, KMeans(n_clusters=kk, n_init=10, random_state=seed).fit_predict(Xs))
                            for Xs in [X_val.apply(lambda col: rng.permutation(col.values)) for _ in range(n_shuffles)]])
        rows.append({"K": kk, "validation users": round(real, 3), "shuffled (baseline)": round(shuffled, 3),
                     "difference": round(real - shuffled, 3)})
    val_k = pd.DataFrame(rows).set_index("K")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(list(k_range), val_k["validation users"], marker="o", label="validation users")
    ax.plot(list(k_range), val_k["shuffled (baseline)"], marker="o", linestyle="--", color="grey", label="shuffled (baseline)")
    mark_k(ax, list(k_range), list(val_k["validation users"]), k, f"K used = {k}")
    ax.set_title(f"Silhouette per K on the validation users (highest at K = {val_k['validation users'].idxmax()})")
    ax.set_xlabel("Number of clusters K"); ax.set_ylabel("Silhouette score"); ax.legend()
    plt.tight_layout(); plt.show()
    return val_k


def own_clustering(X_val, val, km, k, seed):
    """k-means on the validation users alone; every own group is named after the nearest development centroid
    (val["own_group"])."""
    own_km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X_val)
    own = own_km.labels_
    dist = np.linalg.norm(own_km.cluster_centers_[:, None, :] - km.cluster_centers_[None, :, :], axis=2)
    match = pd.Series(dist.argmin(axis=1))
    val["own_group"] = pd.Series(own).map(match).values
    if match.duplicated().any():
        print("WARNING: two of the validation groups are nearest to the same development centroid, so one type does not come back")
    print(f"silhouette, validation users' own clustering: {silhouette_score(X_val, own):.3f}")
    return pd.DataFrame({"named after development group": match,
                         "share of the validation users": [f"{s:.0%}" for s in np.bincount(own) / len(own)],
                         "distance to that centroid": dist.min(axis=1).round(2)}).rename_axis("own group")


def compare_profiles(X_dev, X_val, dev, val, k):
    """Three heatmaps of the cluster centres (development, validation in the development groups, validation own).
    Returns the type names and the difference own minus development."""
    profiles = {
        "development users, development groups":          X_dev.groupby(dev["group"]).mean(),
        "validation users, put in the development groups": X_val.groupby(val["dev_group"]).mean(),
        "validation users, their own clustering (named)":  X_val.groupby(val["own_group"]).mean(),
    }
    types = name_types(profiles["development users, development groups"])      # names from the development centroids
    order = type_order(types, range(k))
    fig, axes = plt.subplots(3, 1, figsize=(13, 3.2 * 3), sharex=True)
    cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])                 # one shared colour bar for the three heatmaps
    for i, (ax, (title, prof)) in enumerate(zip(axes, profiles.items())):
        shown = prof.reindex(order)
        shown.index = [types[g] for g in order]
        sns.heatmap(shown, annot_kws={"size": 11}, ax=ax, cbar=(i == 0), cbar_ax=cbar_ax if i == 0 else None,
                    **{key: v for key, v in HEATMAP.items() if key != "cbar_kws"},
                    cbar_kws=HEATMAP["cbar_kws"] if i == 0 else None)
        ax.set_title(title); ax.set_ylabel(""); ax.set_xlabel("")
    axes[-1].tick_params(axis="x", rotation=30)
    plt.setp(axes[-1].get_xticklabels(), ha="right")
    plt.suptitle("The same three types in new users? Cluster centres, 0 = the average development user", fontweight="bold")
    with warnings.catch_warnings():              # the shared colour bar is not part of the layout grid; that is fine
        warnings.simplefilter("ignore", UserWarning)
        plt.tight_layout(rect=[0, 0, 0.9, 1])
    plt.show()
    diff = (profiles["validation users, their own clustering (named)"].reindex(range(k)) - profiles["development users, development groups"]).round(2)
    print(f"largest difference: {diff.abs().max().max():.2f} (under about 0.3 = small)")
    diff.index = [types[g] for g in diff.index]
    return types, diff


def validation_summary(dev, val, k, sil_dev, sil_val_dev, val_k, diff, sizes):
    return pd.Series({
        "development users": len(dev),
        "validation users": len(val),
        "K": k,
        "silhouette, development": round(sil_dev, 3),
        "silhouette, validation (development model)": round(sil_val_dev, 3),
        f"silhouette, validation own (K = {k})": val_k.loc[k, "validation users"],
        f"shuffled baseline, validation (K = {k})": val_k.loc[k, "shuffled (baseline)"],
        "best K on the validation users (silhouette)": int(val_k["validation users"].idxmax()),
        "largest profile difference (own vs development)": diff.abs().max().max(),
        "group sizes, development": " / ".join(f"{s:.0%}" for s in sizes["development users"]),
        "group sizes, validation (development model)": " / ".join(f"{s:.0%}" for s in sizes["validation users (development model)"]),
    }).to_frame("value")


def save_validation(val, summary, name):
    val.to_parquet(OUT / f"{name}.parquet", index=False)
    val.to_csv(OUT / f"{name}.csv", index=False)
    summary.to_csv(OUT / f"{name}_summary.csv")
    print(f"saved {name}.parquet / .csv ({len(val):,} users) and {name}_summary.csv")


# ===========================================================================
# 05_Feature_experiments: from 7 to 3 features, the final model and its validation
# ===========================================================================

def load_experiments(year, dev_buckets, val_buckets, k_current):
    """The development and validation users (clean), and the groups of 03_Clustering."""
    dev = pd.read_parquet(features_file(year, *dev_buckets))
    val = pd.read_parquet(features_file(year, *val_buckets))
    current = pd.read_parquet(OUT / f"user_groups_{year}_buckets_{dev_buckets[0]:02d}_{dev_buckets[1]:02d}_K{k_current}_clean_no_median_session_listens.parquet")
    current = current.set_index("user_id")["group"]
    print(f"development users: {len(dev)}, validation users: {len(val)}, users with a group from 03_Clustering: {len(current)}")
    return dev, val, current


def plot_feature_histograms(X, features):
    """Every feature on its own (z-scores)."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for ax, f in zip(axes.flat, features):
        sns.histplot(X[f], bins=40, ax=ax)
        ax.set_title(f, fontsize=13); ax.set_xlabel("z-score (after the log where used)"); ax.set_ylabel("Number of users")
    axes.flat[-1].axis("off")
    plt.suptitle("Every feature on its own (development users, prepared as in 03_Clustering)", fontsize=15, fontweight="bold")
    plt.tight_layout(); plt.show()


SPREAD = "distance between the cluster means (SD)"


def feature_separation(X, dev, current, features):
    """The cluster centroids of 03 per feature, and the distance between the highest and the lowest one (in SD).
    Returns the features sorted by that distance and the centroids."""
    groups = dev.loc[X.index, "user_id"].map(current)
    has_group = groups.notna()
    Xg, g = X[has_group], groups[has_group].astype(int)
    profile = Xg.groupby(g).mean().T.round(2)                      # the cluster centroids of 03, one column per cluster
    profile.columns = [f"group {c}" for c in profile.columns]
    single = pd.DataFrame({
        SPREAD: profile.max(axis=1) - profile.min(axis=1),
        "skew (original values)": dev[features].skew().round(3),
    }).sort_values(SPREAD, ascending=False)
    return single, profile


def gap_row(t, k):
    """Silhouette, shuffled and gap at K = k from a silhouette_vs_baseline table."""
    return {f"silhouette K = {k}": t.loc[k, "real"], f"shuffled K = {k}": t.loc[k, "shuffled"], f"gap K = {k}": t.loc[k, "gap"]}


def proxy_test(dev, X, features, a, b, k, n_shuffles, rng, seed, log_offset):
    """Are a and b proxies? Their correlation, a scatter plot, and k-means without one, the other or both."""
    rho = dev[[a, b]].corr(method="spearman").iloc[0, 1]
    print(f"Spearman correlation: {rho:.2f}")
    plt.figure(figsize=(6, 5))
    plt.scatter(X[a], X[b], s=8, alpha=.4)
    plt.xlabel(f"{a} (scaled, log)"); plt.ylabel(f"{b} (scaled, log)")
    plt.title(f"Proxies? Spearman = {rho:.2f}")
    plt.tight_layout(); plt.show()
    rows = []
    for left_out in [None, a, b, "both"]:
        feats = [f for f in features if f != left_out and not (left_out == "both" and f in (a, b))]
        Z = make_prepare(feats, dev, log_offset)(dev)
        t = silhouette_vs_baseline(Z, [k], n_shuffles, rng, seed)
        rows.append({"left out": left_out or "nothing (all 7)", "features": len(feats), "users": len(Z), **gap_row(t, k)})
    return pd.DataFrame(rows)


def leave_out_test(dev, features, leave_out, k_range, k, n_shuffles, rng, seed, log_offset):
    """k-means without the features in each entry of leave_out ({name: [features]})."""
    rows = []
    for name, out in leave_out.items():
        feats = [f for f in features if f not in out]
        Z = make_prepare(feats, dev, log_offset)(dev)
        t = silhouette_vs_baseline(Z, k_range, n_shuffles, rng, seed)
        rows.append({"left out": name, "features": len(feats), "users": len(Z), **gap_row(t, k),
                     "best K (largest gap)": t["gap"].idxmax()})
    return pd.DataFrame(rows).set_index("left out")


def redundancy_test(dev, X, bases, a, b, k_range, k, n_shuffles, rng, seed, log_offset):
    """Is a or b redundant? Their correlation (and with genre_entropy), a scatter plot, and k-means without one
    of them, starting from each feature set in bases ({name: [features]})."""
    rho = dev[[a, b]].corr(method="spearman").iloc[0, 1]
    print(f"Spearman correlation {a} / {b}: {rho:.2f}")
    print("for comparison, both with genre_entropy:",
          f"{dev[[a, 'genre_entropy']].corr(method='spearman').iloc[0, 1]:.2f} and {dev[[b, 'genre_entropy']].corr(method='spearman').iloc[0, 1]:.2f}")
    plt.figure(figsize=(6, 5))
    plt.scatter(X[a], X[b], s=8, alpha=.4)
    plt.xlabel(f"{a} (z-score)"); plt.ylabel(f"{b} (z-score)")
    plt.title(f"Redundant? Spearman = {rho:.2f}")
    plt.tight_layout(); plt.show()
    rows = []
    for base_name, base in bases.items():
        for out in [None, a, b]:
            feats = [f for f in base if f != out]
            Z = make_prepare(feats, dev, log_offset)(dev)
            t = silhouette_vs_baseline(Z, k_range, n_shuffles, rng, seed)
            rows.append({"starting from": base_name, "left out": out or "nothing", "features": len(feats), **gap_row(t, k)})
    return pd.DataFrame(rows).set_index(["starting from", "left out"])


def all_combinations(dev, features, reference, k_range, k, n_shuffles, rng, seed, log_offset):
    """Every pair and trio of features, each with its own shuffled baseline, sorted by the largest gap."""
    rows = []
    for r in (2, 3):
        for combo in combinations(features, r):
            t = silhouette_vs_baseline(make_prepare(list(combo), dev, log_offset)(dev), k_range, n_shuffles, rng, seed)
            best = t["gap"].idxmax()
            rows.append({"features": " + ".join(combo), "n": r, "best K": best, "silhouette": t.loc[best, "real"],
                         "shuffled": t.loc[best, "shuffled"], "gap": t.loc[best, "gap"],
                         f"silhouette K = {k}": t.loc[k, "real"], f"gap K = {k}": t.loc[k, "gap"]})
    all_combos = pd.DataFrame(rows).sort_values("gap", ascending=False).reset_index(drop=True)
    print(f"All 7 features: best gap {reference['gap'].max():.3f} (K = {reference['gap'].idxmax()}), "
          f"gap at K = {k}: {reference.loc[k, 'gap']:.3f}")
    return all_combos


def final_model(dev, top3, reference, k_range, k, n_shuffles, rng, seed, log_offset):
    """The final model: k-means on the three features. Silhouette, shuffled baseline and inertia per K,
    5 other seeds, and the elbow and silhouette charts. Returns the preparation, the prepared users, the curve,
    the model and the labels."""
    print("the three features that separate most:", top3)
    prep = make_prepare(top3, dev, log_offset)
    X = prep(dev)
    curve = silhouette_vs_baseline(X, k_range, n_shuffles, rng, seed)
    curve["inertia (elbow)"] = [round(kmeans(X, kk, seed).inertia_, 1) for kk in k_range]
    km = kmeans(X, k, seed)
    labels = pd.Series(km.labels_, index=X.index)
    print(f"K = {k}: silhouette {silhouette_score(X, km.labels_):.3f} (all 7 features: {reference.loc[k, 'real']:.3f})")
    seeds = [kmeans(X, k, seed=s) for s in range(1, 6)]
    sils = [silhouette_score(X, m.labels_) for m in seeds]
    print(f"5 other seeds: silhouette {min(sils):.3f} to {max(sils):.3f}, "
          f"inertia {min(m.inertia_ for m in seeds):.1f} to {max(m.inertia_ for m in seeds):.1f} (seed {seed}: {km.inertia_:.1f})")
    ks = list(curve.index)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(ks, curve["inertia (elbow)"], marker="o")
    mark_k(axes[0], ks, list(curve["inertia (elbow)"]), k)
    axes[0].set_title("Elbow: inertia (WCSS) per K"); axes[0].set_xlabel("Number of clusters K"); axes[0].set_ylabel("Inertia (WCSS)")
    axes[1].plot(ks, curve["real"], marker="o", label="real data")
    axes[1].plot(ks, curve["shuffled"], marker="o", linestyle="--", color="grey", label="shuffled data (baseline)")
    mark_k(axes[1], ks, list(curve["real"]), k, f"K = {k}: highest silhouette", offset=(14, -22))
    axes[1].set_title("Silhouette per K, three features"); axes[1].set_xlabel("Number of clusters K"); axes[1].set_ylabel("Silhouette score")
    axes[1].legend(loc="center left")
    plt.tight_layout(); plt.show()
    return prep, X, curve, km, labels


def final_types(dev, X, labels, top3):
    """Names the three types, draws their centroids as a heatmap and returns the names and the medians per type
    on the original scale."""
    sizes = labels.value_counts().sort_index()
    centroids = X.groupby(labels).mean()
    types = name_types(centroids)                                  # {group number: listener type}
    order = sorted(centroids.index, key=lambda g: TYPE_ORDER.index(types[g]))
    prof = centroids.loc[order]
    prof.index = [f"{types[g]} (n={sizes[g]}, {sizes[g] / len(X):.0%})" for g in order]
    plt.figure(figsize=(9, 3.6))
    sns.heatmap(prof, annot_kws={"size": 13}, **HEATMAP)
    plt.title("The three listener types: cluster centres (0 = the average user)")
    plt.tight_layout(); plt.show()
    med = dev.loc[X.index, top3].groupby(labels).median()
    med.index = [f"{g}: {types[g]}" for g in med.index]
    med.loc["all users"] = dev.loc[X.index, top3].median()
    print("medians on the original scale:")
    return types, med.round(3)


def plot_types(X, labels, types, x="album_continuity", y="artist_entropy"):
    """Every user on two features as k-means sees them (z-scores), coloured by type; large dots = cluster centres
    (as in RQ4). A third feature is not on the axes, so the groups overlap a little more here than for k-means."""
    sizes = labels.value_counts().sort_index()
    centroids = X.groupby(labels).mean()
    order = sorted(centroids.index, key=lambda g: TYPE_ORDER.index(types[g]))
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for g in order:
        pts = X[labels == g]
        ax.scatter(pts[x], pts[y], s=16, alpha=0.5, color=TYPE_COLORS[types[g]], edgecolors="none",
                   label=f"{types[g]} ({sizes[g] / len(X):.0%})")
        cx, cy = centroids.loc[g, x], centroids.loc[g, y]
        ax.scatter(cx, cy, s=280, color=TYPE_COLORS[types[g]], edgecolors="white", linewidths=2.5, zorder=5)
        ax.annotate(types[g], (cx, cy), xytext=(12, 10), textcoords="offset points", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel(f"{x} (z-score)"); ax.set_ylabel(f"{y} (z-score)")
    ax.set_title("The three listener types (large dots = cluster centres)")
    ax.legend(title="listener type", loc="lower right")
    plt.tight_layout(); plt.show()


def validate_models(models, dev, val, k_range, seed, log_offset):
    """Each model ({name: (features, K)}) learned on the development users and used on the validation users:
    silhouettes, group sizes, the largest difference between the own and the development centroids (in SD)
    and the best own K of the validation users."""
    rows = []
    for name, (feats, k) in models.items():
        prep = make_prepare(feats, dev, log_offset)
        Zd, Zv = prep(dev), prep(val)
        model = kmeans(Zd, k, seed)
        on_val = model.predict(Zv)
        own = kmeans(Zv, k, seed)
        # name every own group after the nearest development centroid, then compare the centroids (in SD)
        dist = np.linalg.norm(own.cluster_centers_[:, None, :] - model.cluster_centers_[None, :, :], axis=2)
        nearest = dist.argmin(axis=1)
        profile_diff = np.abs(own.cluster_centers_ - model.cluster_centers_[nearest]).max()
        own_sil = {kk: silhouette_score(Zv, kmeans(Zv, kk, seed).labels_) for kk in k_range}
        fmt = lambda lab: " / ".join(f"{s:.0%}" for s in np.bincount(lab) / len(lab))
        rows.append({"model": name, "features": len(feats),
                     "silhouette, development": round(silhouette_score(Zd, model.labels_), 3),
                     "silhouette, validation (development model)": round(silhouette_score(Zv, on_val), 3),
                     "group sizes, development": fmt(model.labels_),
                     "group sizes, validation": fmt(on_val),
                     "largest profile difference, own vs development (SD)": round(profile_diff, 2) if len(set(nearest)) == k else "a type is missing",
                     "best own K (validation)": max(own_sil, key=own_sil.get)})
    return pd.DataFrame(rows).set_index("model")


def experiments_summary(reference, leave_out, explorer_curve, top3_curve, top3):
    """Before (7 features), after removing noise (5), the explorer trio and the final model (3)."""
    return pd.DataFrame({
        "all 7 features (03_Clustering)": {"K": 3, "silhouette": reference.loc[3, "real"], "shuffled": reference.loc[3, "shuffled"], "gap": reference.loc[3, "gap"]},
        "5 features (without niche_share, back_to_back_repeat)": {"K": 3, "silhouette": leave_out.loc["niche_share + back_to_back_repeat", "silhouette K = 3"],
            "shuffled": leave_out.loc["niche_share + back_to_back_repeat", "shuffled K = 3"], "gap": leave_out.loc["niche_share + back_to_back_repeat", "gap K = 3"]},
        "explorer trio (best set of part 4)": {"K": 2, "silhouette": explorer_curve.loc[2, "real"],
                                                "shuffled": explorer_curve.loc[2, "shuffled"], "gap": explorer_curve.loc[2, "gap"]},
        "final model: top three (" + ", ".join(top3) + ")": {"K": 3, "silhouette": top3_curve.loc[3, "real"], "shuffled": top3_curve.loc[3, "shuffled"], "gap": top3_curve.loc[3, "gap"]},
    }).T


def save_experiments(tables, year, dev_buckets, dev, X_top3, labels_top3):
    """Every table of 05 as feature_experiments_<name>_... .csv, and the groups of the final model."""
    tag = f"{year}_buckets_{dev_buckets[0]:02d}_{dev_buckets[1]:02d}"
    for name, (table, keep_index) in tables.items():
        table.to_csv(OUT / f"feature_experiments_{name}_{tag}.csv", index=keep_index)
    out = dev.loc[X_top3.index, ["user_id", "bucket"]].assign(group_top3=labels_top3.values)
    out.to_csv(OUT / f"user_groups_{tag}_K3_top3.csv", index=False)
    print("saved feature_experiments_*.csv and user_groups_..._K3_top3.csv in Processed Data/")
