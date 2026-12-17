"""
describe_clusters.py - name the K-means session clusters and describe what is in them.

Used by 04_kmeans_clustering.ipynb, after K-means is fitted on repeat_share and artist_share:

    names    = name_clusters(model, FEATURES)          # fixed order and a name per cluster
    other    = other_features(df, model.labels_, names, columns)
    examples = typical_sessions(X, model, n=1)
    genres   = genre_shares(listens, df, model.labels_, names)
    users    = user_mix(df, model.labels_, names)
"""

import numpy as np
import pandas as pd

# the three session types, in the order they are numbered after name_clusters
NAMES = ["focused", "repeat", "exploring"]


def name_clusters(model, features):
    """Give the three clusters a fixed order and a name, from their centres:

    repeat     the cluster with the highest repeat_share
    focused    of the other two, the one with the lowest artist_share (few artists)
    exploring  the last one (many artists)

    K-means numbers its clusters at random, so the same cluster can be 0 with one seed and 2
    with another. This renumbers the model in place (labels_ and cluster_centers_, so predict()
    gives the new numbers too) as 0 = focused, 1 = repeat, 2 = exploring, and returns the names."""
    if model.n_clusters != 3:
        raise ValueError(f"the names are made for K = 3, the model has K = {model.n_clusters}")
    centres = pd.DataFrame(model.cluster_centers_, columns=features)
    repeat = centres["repeat_share"].idxmax()
    rest = centres.drop(index=repeat)
    focused = rest["artist_share"].idxmin()
    exploring = rest.drop(index=focused).index[0]

    order = [focused, repeat, exploring]                 # old number of new cluster 0, 1, 2
    new_number = np.empty(3, dtype=int)
    new_number[order] = range(3)
    model.cluster_centers_ = model.cluster_centers_[order]
    model.labels_ = new_number[model.labels_]
    return list(NAMES)


def other_features(df, labels, names, columns):
    """Mean of features K-means did not use, per cluster and for all sessions.
    They show what else sets the clusters apart (length, albums, genres)."""
    table = df[columns].groupby(np.asarray(labels)).mean()
    table.index = names
    table.loc["all sessions"] = df[columns].mean()
    table.index.name = "cluster"
    return table.round(2)


def typical_sessions(X, model, n=1, random_state=42):
    """For each cluster, n sessions that lie closest to its centre (in the scaled features).

    Many sessions share exactly the same feature values (they are fractions of 5-25 listens),
    so the closest distance is often shared by hundreds of sessions: n of them are drawn at
    random. Returns {cluster number: [row positions in X]}."""
    rng = np.random.default_rng(random_state)
    picks = {}
    for c, centre in enumerate(model.cluster_centers_):
        rows = np.flatnonzero(model.labels_ == c)
        dist = np.linalg.norm(X[rows] - centre, axis=1)
        closest = rows[np.isclose(dist, dist.min())]
        picks[c] = list(rng.choice(closest, size=min(n, len(closest)), replace=False))
    return picks


def show_session(listens, session_id):
    """The listens of one session, in order: position, artist, track, album, genre family."""
    s = listens[listens["session_id"] == session_id].sort_values("position_in_session")
    cols = ["position_in_session", "artist_title", "track_title", "album_title", "genre_family"]
    return s[cols].rename(columns={"position_in_session": "#", "artist_title": "artist",
                                   "track_title": "track", "album_title": "album",
                                   "genre_family": "genre"}).set_index("#")


def genre_shares(listens, df, labels, names, top=10):
    """Share of listens (%) in each genre family, per cluster and for all sessions.

    Only listens with a genre are counted (about 69% of them), so each column sums to 100 over
    all genre families; the table shows the `top` most common ones overall."""
    cluster_of = pd.Series(np.asarray(labels), index=df["session_id"])
    tagged = listens.dropna(subset=["genre_family"])
    tagged = tagged.assign(cluster=tagged["session_id"].map(cluster_of))
    table = pd.crosstab(tagged["genre_family"], tagged["cluster"], normalize="columns") * 100
    table.columns = names
    table["all sessions"] = tagged["genre_family"].value_counts(normalize=True) * 100
    table = table.sort_values("all sessions", ascending=False).head(top)
    table.index.name = "genre family"
    return table.round(1)


def user_mix(df, labels, names):
    """How the session types are spread over the users.

    Per user: the share of their sessions in each cluster. Returned per cluster:
    users_with_any_%      users with at least one session of this type
    median_user_share_%   the median user's share of sessions of this type
    users_mostly_%        users with more than half of their sessions of this type"""
    per_user = pd.crosstab(df["user_id"], np.asarray(labels), normalize="index") * 100
    per_user.columns = names
    summary = pd.DataFrame({
        "users_with_any_%": (per_user > 0).mean() * 100,
        "median_user_share_%": per_user.median(),
        "users_mostly_%": (per_user > 50).mean() * 100,
    })
    summary.index.name = "cluster"
    return summary.round(1), per_user
