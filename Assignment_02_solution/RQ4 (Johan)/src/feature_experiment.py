"""
feature_experiment.py - does K-means choose the same K when the features change?

Used by 03_feature_experiment.ipynb. Every scenario has an id (E0, E1, ...) and is a dict:

    {"name": "Base + genre",                         # shown in tables and plots
     "features": ["repeat_share", "artist_share", "n_genres"],
     "min_genre_coverage": 0.5}                      # optional: only cluster these sessions

Each one is run with the same procedure as 04_kmeans_clustering.ipynb (scale -> K-means for every
K -> elbow). The first scenario is the baseline that the others are compared with.

    per_k, summary, labels, models = run_experiment(df, SCENARIOS, K_RANGE)
    plot_chosen_k(summary, K_RANGE)
    plot_wcss_curves(per_k, summary)
    plot_silhouette_curves(per_k, summary)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.kmeans_elbow import (BLUE, RED, TEXT, TEXT_SOFT, _style, find_elbow, finish,
                              fit_kmeans, scale, try_ks)

# one fixed colour per scenario, in the order the scenarios are listed (blue, orange, aqua, yellow, violet)
SCENARIO_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5ad8"]


# ------------------------------------------------------------------
#  Run
# ------------------------------------------------------------------

def sessions_for(df, scenario):
    """The sessions a scenario clusters: all of them, or only those with at least
    `min_genre_coverage` of their listens tagged with a genre."""
    min_coverage = scenario.get("min_genre_coverage")
    return df if min_coverage is None else df[df["genre_coverage"] >= min_coverage]


def label(sid, scenario):
    """Short text for tables and plots, e.g. "E1 Album instead of artist"."""
    return f"{sid} {scenario['name']}"


def run_experiment(df, scenarios, ks, random_state=42, n_init=10, silhouette_sample=10_000):
    """Run the elbow procedure for every scenario.

    Returns
    per_k    one row per scenario and K: wcss, wcss_left_% (WCSS as % of the WCSS at K = 1), silhouette
    summary  one row per scenario: the sessions used, the elbow K, the K with the best silhouette, and
             how similar its clustering (at its elbow K) is to the first scenario's (adjusted Rand index)
    labels   {id: cluster of each session at the scenario's elbow K, indexed by session_id}
    models   {id: the K-means model at the scenario's elbow K}

    WCSS grows with the number of features (each standardised feature adds the same amount
    of spread), so raw WCSS cannot be compared between scenarios. wcss_left_% can: it is the
    share of the spread that is still inside the clusters.

    A scenario with a filter clusters fewer sessions, so its ARI is computed on the sessions it
    keeps: the baseline's clusters of those same sessions against the scenario's."""
    per_k, rows, labels, models = [], [], {}, {}
    for sid, scenario in scenarios.items():
        data, features = sessions_for(df, scenario), scenario["features"]
        X = scale(data, features)
        res = try_ks(X, ks, random_state, n_init, silhouette_sample, verbose=False)
        res.insert(0, "id", sid)
        res["wcss_left_%"] = (res["wcss"] / res.loc[res["k"] == 1, "wcss"].iloc[0] * 100).round(1)
        per_k.append(res)

        elbow = find_elbow(res, verbose=False)
        best = res.loc[res["silhouette"].idxmax()]
        model = fit_kmeans(X, elbow, random_state, n_init)
        labels[sid] = pd.Series(model.labels_, index=data["session_id"].values)
        models[sid] = model

        rows.append({"id": sid,
                     "name": scenario["name"],
                     "features": ", ".join(features),
                     "n_features": len(features),
                     "sessions_%": round(len(data) / len(df) * 100, 1),
                     "elbow_k": elbow,
                     "silhouette_at_elbow": res.loc[res["k"] == elbow, "silhouette"].iloc[0],
                     "best_silhouette_k": int(best["k"]),
                     "best_silhouette": best["silhouette"],
                     "wcss_left_at_elbow_%": res.loc[res["k"] == elbow, "wcss_left_%"].iloc[0]})
        print(f"{label(sid, scenario):<32} elbow K = {elbow}, best silhouette at K = {int(best['k'])}")

    summary = pd.DataFrame(rows)
    baseline = labels[summary["id"].iloc[0]]
    summary["ari_vs_baseline"] = [round(adjusted_rand_score(baseline.loc[labels[s].index], labels[s]), 3)
                                  for s in summary["id"]]
    return pd.concat(per_k, ignore_index=True), summary, labels, models


def seed_check(df, scenarios, ks, seeds, n_init=10):
    """The elbow K of every scenario for several random seeds (no silhouette, to keep it fast).
    If a scenario's elbow K changes with the seed, its elbow is not a stable result."""
    table = {}
    for sid, scenario in scenarios.items():
        X = scale(sessions_for(df, scenario), scenario["features"])
        table[sid] = [find_elbow(try_ks(X, ks, seed, n_init, silhouette_sample=None, verbose=False), verbose=False)
                      for seed in seeds]
        print(f"{label(sid, scenario):<32} elbow K per seed: {table[sid]}")
    out = pd.DataFrame(table, index=[f"seed {s}" for s in seeds]).T
    out.index.name = "id"
    out["same_k_every_seed"] = out.nunique(axis=1) == 1
    return out


def cluster_overlap(labels_a, labels_b, name_a="baseline", name_b="variant"):
    """Where the sessions of each cluster in A end up in B, in % of A's cluster (rows sum to 100).
    Only sessions clustered in both are compared (labels are indexed by session_id).
    A row with one value near 100 means that cluster survived the change of features."""
    a = labels_a.loc[labels_b.index]
    table = pd.crosstab(pd.Series(a.values, name=f"{name_a} cluster"),
                        pd.Series(labels_b.values, name=f"{name_b} cluster"), normalize="index")
    return (table * 100).round(1)


# ------------------------------------------------------------------
#  Plots
# ------------------------------------------------------------------

def _labels(summary):
    return [f"{i} {n}" for i, n in zip(summary["id"], summary["name"])]


def _colours(summary):
    return dict(zip(summary["id"], SCENARIO_COLOURS))


def plot_chosen_k(summary, ks, save_path=None):
    """The headline: for each scenario, the K chosen by the elbow (filled dot) and the K with the
    best silhouette score (ring). Scenarios with the same answer line up in one column."""
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(summary) + 1.6))
    y = np.arange(len(summary))[::-1]
    ax.scatter(summary["elbow_k"], y, s=140, color=BLUE, zorder=3, label="elbow K")
    ax.scatter(summary["best_silhouette_k"], y, s=320, facecolors="none", edgecolors=RED, linewidths=2,
               zorder=4, label="best silhouette K")
    ax.set_yticks(y, _labels(summary))
    ax.set_xticks(list(ks))
    ax.set_xlim(min(ks) - 0.5, max(ks) + 0.5)
    ax.set_ylim(-0.7, len(summary) - 0.3)
    _style(ax, "Chosen K per scenario", "Number of clusters K", "")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, labelcolor=TEXT)
    finish(fig, save_path)


def _plot_curves(per_k, summary, column, title, ylabel, save_path, skip_k1=False):
    colours = _colours(summary)
    fig, ax = plt.subplots(figsize=(9, 5))
    for (_, row), text in zip(summary.iterrows(), _labels(summary)):
        res = per_k[per_k["id"] == row["id"]]
        if skip_k1:
            res = res[res["k"] > 1]
        c = colours[row["id"]]
        ax.plot(res["k"], res[column], color=c, linewidth=2, marker="o", markersize=6, label=text)
        at = res[res["k"] == row["elbow_k"]]   # ring the scenario's elbow
        ax.scatter(at["k"], at[column], s=170, facecolors="none", edgecolors=c, linewidths=2, zorder=3)
    _style(ax, title, "Number of clusters K", ylabel)
    ax.set_xticks(sorted(per_k["k"].unique()) if not skip_k1 else sorted(per_k.loc[per_k["k"] > 1, "k"].unique()))
    ax.legend(frameon=False, labelcolor=TEXT, title="scenario (ring = its elbow)", title_fontsize=9)
    finish(fig, save_path)


def plot_wcss_curves(per_k, summary, save_path=None):
    """WCSS as % of the WCSS at K = 1, one line per scenario, with each scenario's elbow ringed."""
    _plot_curves(per_k, summary, "wcss_left_%", "WCSS left, as % of K = 1 (lower = tighter clusters)",
                 "WCSS (% of K = 1)", save_path)


def plot_silhouette_curves(per_k, summary, save_path=None):
    """Silhouette score per K, one line per scenario, with each scenario's elbow ringed."""
    _plot_curves(per_k, summary, "silhouette", "Silhouette score (higher = better separated clusters)",
                 "Mean silhouette score", save_path, skip_k1=True)
