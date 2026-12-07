"""
kmeans_elbow.py - K-means on the session features, and the elbow method to choose K.

Used by 04_kmeans_clustering.ipynb, one function per step:

    from src.kmeans_elbow import load_features, scale, try_ks, find_elbow, ...

    df       = load_features(FEATURES_FILE, FEATURES)
    X        = scale(df, FEATURES)
    results  = try_ks(X, K_RANGE)          # WCSS (and silhouette) for every K
    best_k   = find_elbow(results)         # the elbow, found with KneeLocator
    model    = fit_kmeans(X, best_k)

The method follows lecture 10 (Clustering): fit K-means for a range of K, compute the
within-cluster sum of squares (WCSS, scikit-learn calls it inertia) for each, plot WCSS
against K, and pick the K where the curve bends (the "elbow").
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from kneed import KneeLocator
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# colours: one blue for single-series charts, blue <-> red with a gray middle for above/below average
BLUE = "#257de0"
RED = "#ec4647"
GRAY_MID = "#efefef"
TEXT = "#191919"
TEXT_SOFT = "#666666"


# ------------------------------------------------------------------
#  Data
# ------------------------------------------------------------------

def load_features(path, columns):
    """Read the session features CSV and check that the chosen columns are there.
    Only empty cells count as missing (names like "None" are real values in this data)."""
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"not in {path}: {missing}. The columns are: {list(df.columns)}")
    print(f"{len(df):,} sessions from {df['user_id'].nunique():,} users, clustering on {len(columns)} features: {', '.join(columns)}")
    return df


def scale(df, columns):
    """Standardise each feature to mean 0 and standard deviation 1.

    K-means uses Euclidean distance, so without this the feature with the largest numbers
    decides the clusters: n_listens runs from 5 to 25, the shares only from 0 to 1."""
    return StandardScaler().fit_transform(df[columns])


# ------------------------------------------------------------------
#  K-means for many K
# ------------------------------------------------------------------

def fit_kmeans(X, k, random_state=42, n_init=10):
    """One K-means model. n_init: K-means starts from random centroids, so it is run
    n_init times and the run with the lowest WCSS is kept."""
    return KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit(X)


def try_ks(X, ks, random_state=42, n_init=10, silhouette_sample=10_000, verbose=True):
    """Fit K-means for every K in ks and return one row per K with:

    wcss        within-cluster sum of squares (lower = tighter clusters; always falls as K grows)
    wcss_drop   how much lower the WCSS is than for the K before it, in % (the elbow is where this gets small)
    silhouette  mean silhouette score, -1 to 1 (higher = better separated clusters; not defined for K = 1)

    The silhouette compares every point with every other point, which is too slow for all
    sessions, so it is computed on a random sample of `silhouette_sample` sessions
    (None = skip the silhouette, which makes the run much faster)."""
    rows = []
    for k in ks:
        model = fit_kmeans(X, k, random_state, n_init)
        sil = np.nan
        if k > 1 and silhouette_sample:
            sil = silhouette_score(X, model.labels_, sample_size=min(silhouette_sample, len(X)), random_state=random_state)
        rows.append({"k": k, "wcss": model.inertia_, "silhouette": sil})
        if verbose:
            print(f"K = {k:>2}: WCSS = {model.inertia_:>12,.0f}" + (f", silhouette = {sil:.3f}" if not np.isnan(sil) else ""))

    results = pd.DataFrame(rows)
    results["wcss_drop"] = (-results["wcss"].pct_change() * 100).round(1)
    results["wcss"] = results["wcss"].round(0)
    results["silhouette"] = results["silhouette"].round(3)
    return results[["k", "wcss", "wcss_drop", "silhouette"]]


def find_elbow(results, verbose=True):
    """The elbow of the WCSS curve, found with KneeLocator (the kneed library, as in the lecture):
    the K where the curve is furthest below the straight line from its first to its last point."""
    knee = KneeLocator(results["k"], results["wcss"], curve="convex", direction="decreasing").elbow
    if knee is None:
        if verbose:
            print("KneeLocator found no elbow: choose K by looking at the plot")
        return None
    knee = int(knee)
    if verbose:
        print(f"The elbow is at K = {knee}")
    return knee


# ------------------------------------------------------------------
#  Plots
# ------------------------------------------------------------------

def finish(fig, save_path=None):
    """Save the figure (if a path is given) and show it."""
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=TEXT, fontsize=12)
    ax.set_xlabel(xlabel, color=TEXT_SOFT)
    ax.set_ylabel(ylabel, color=TEXT_SOFT)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=TEXT_SOFT)


def _mark_k(ax, results, column, k, label, offset=(12, 10)):
    """Ring and label the point for the chosen K."""
    if k is None or k not in set(results["k"]):
        return
    y = results.loc[results["k"] == k, column].iloc[0]
    ax.scatter([k], [y], s=160, facecolors="none", edgecolors=RED, linewidths=2, zorder=3)
    ax.annotate(label, (k, y), xytext=offset, textcoords="offset points", color=TEXT, fontsize=10)


def plot_elbow(results, elbow_k=None):
    """WCSS against K, with the elbow ringed."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(results["k"], results["wcss"], color=BLUE, linewidth=2, marker="o", markersize=7)
    _mark_k(ax, results, "wcss", elbow_k, f"elbow: K = {elbow_k}")
    _style(ax, "Elbow method: WCSS for each K", "Number of clusters K", "WCSS (inertia)")
    ax.set_xticks(results["k"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    plt.show()


def plot_silhouette(results, elbow_k=None):
    """Silhouette score against K (K = 1 has none), with the elbow K ringed for comparison."""
    res = results.dropna(subset=["silhouette"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(res["k"], res["silhouette"], color=BLUE, linewidth=2, marker="o", markersize=7)
    _mark_k(ax, res, "silhouette", elbow_k, f"elbow: K = {elbow_k}", offset=(10, -36))
    _style(ax, "Silhouette score for each K (higher is better)", "Number of clusters K", "Mean silhouette score")
    ax.set_xticks(res["k"])
    plt.show()


# ------------------------------------------------------------------
#  Describe the clusters
# ------------------------------------------------------------------

def cluster_profiles(df, labels, columns):
    """One row per cluster: its size, share of all sessions, and the mean of each feature
    in the original units (so it can be read directly, e.g. "18 listens, 5% repeats")."""
    profile = df[columns].groupby(labels).mean().round(2)
    profile.insert(0, "share_%", (pd.Series(labels).value_counts(normalize=True).sort_index() * 100).round(1))
    profile.insert(0, "sessions", pd.Series(labels).value_counts().sort_index())
    profile.index.name = "cluster"
    return profile


CLUSTER_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed order: cluster 0, 1, 2, ...


def plot_clusters_2d(df, labels, x, y, sample=20_000, random_state=42, title=None, save_path=None):
    """Scatter plot of the sessions on two features, coloured by cluster, in the original units.

    Only works for exactly two features, which is why it is only shown when K-means clusters on two.
    With ~250,000 sessions the points would cover each other, so a random sample of `sample`
    sessions is drawn (the cluster centres are computed from all sessions). Points are small and
    see-through, so dense areas look darker. The centres are drawn as large rings."""
    labels = np.asarray(labels)
    k = len(np.unique(labels))
    if k > len(CLUSTER_COLOURS):
        raise ValueError(f"at most {len(CLUSTER_COLOURS)} clusters can be coloured, got {k}")

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(df), size=min(sample, len(df)), replace=False)
    pts = df[[x, y]].to_numpy()[idx]
    pts_labels = labels[idx]
    centres = df[[x, y]].groupby(labels).mean()
    shares = pd.Series(labels).value_counts(normalize=True).sort_index() * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    for c in range(k):
        mask = pts_labels == c
        ax.scatter(pts[mask, 0], pts[mask, 1], s=6, alpha=0.25, color=CLUSTER_COLOURS[c], linewidths=0,
                   label=f"cluster {c} ({shares[c]:.0f}% of sessions)")
    for c in range(k):
        cx, cy = centres.loc[c, x], centres.loc[c, y]
        ax.scatter([cx], [cy], s=220, color=CLUSTER_COLOURS[c], edgecolors="white", linewidths=2.5, zorder=3)
        ax.annotate(f"cluster {c}", (cx, cy), xytext=(12, 8), textcoords="offset points",
                    color=TEXT, fontsize=10, fontweight="bold")

    _style(ax, title or f"Sessions by cluster ({len(idx):,} of {len(df):,} sessions shown; large dots = cluster centres)",
           x, y)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, markerscale=3)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    for text in legend.get_texts():
        text.set_color(TEXT)
    finish(fig, save_path)


def plot_centroids(model, columns, title="Cluster centres (standard deviations from the average session)", save_path=None):
    """Heatmap of the cluster centres in standardised units: how far above (red) or below (blue)
    the average session each cluster is on each feature, in standard deviations."""
    from matplotlib.colors import LinearSegmentedColormap

    centres = pd.DataFrame(model.cluster_centers_, columns=columns)
    limit = max(1.0, float(np.abs(centres.values).max()))
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, GRAY_MID, RED])

    fig, ax = plt.subplots(figsize=(1.6 * len(columns) + 2, 0.55 * len(centres) + 1.5))
    image = ax.imshow(centres.values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    for i in range(centres.shape[0]):
        for j in range(centres.shape[1]):
            ax.text(j, i, f"{centres.iat[i, j]:+.1f}", ha="center", va="center", color=TEXT, fontsize=10)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(centres)), [f"cluster {i}" for i in centres.index])
    ax.tick_params(length=0, colors=TEXT_SOFT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12)
    fig.colorbar(image, ax=ax, shrink=0.8, label="standard deviations from the average")
    finish(fig, save_path)
