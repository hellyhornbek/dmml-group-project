"""Shared methods for the RQ2 notebooks.

All functions take a dataframe with one row per user, year and item (artist or genre),
with at least the columns year, user_id and, where needed, share.
A listener-year is all listens of one listener in one calendar year.

Use in a notebook in this folder:
    from common import *

Run order of the notebooks (each one reads files the earlier ones write to Output/):
    00_Outliers -> 01_Distrubution -> 02_Artist_Gaussian -> 04_Coverage_per_year -> 05_Test -> 06_Hypothesis_test
"""
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
from kneed import KneeLocator


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

# The datasets are read as Parquet (converted from the CSVs made by Pre-Processing.ipynb;
# the CSVs were deleted after conversion). Parquet reads only the columns asked for, and with
# `filters` only the rows of the chosen years, so the 16 M-row artist file loads in seconds.
ARTIST_FILE = "Data/user_artist_bucket_00_09_2005_2026.parquet"
GENRE_FILES = [f"Data/user_genre_bucket_00_09_{p}.parquet"
               for p in ["2005_2011", "2012_2016", "2017_2019", "2020_2021", "2022_2023", "2024_2026"]]


def load_artists(years, path=ARTIST_FILE, usecols=("year", "user_id", "listens", "share")):
    """Read the artist file, only the chosen years and columns."""
    return pd.read_parquet(path, columns=list(usecols), filters=[("year", "in", list(years))])


def load_genres(years, columns=("year", "user_id", "share"), files=GENRE_FILES):
    """Read the six genre files (one per year range), only the chosen years and columns."""
    return pd.concat(pd.read_parquet(f, columns=list(columns), filters=[("year", "in", list(years))])
                     for f in files)


def count_artists_all_years(path=ARTIST_FILE):
    """Number of different artists per listener per year for every year in the file
    (one row per artist, listener and year, so the count is the number of rows)."""
    df = pd.read_parquet(path, columns=["year", "user_id"])
    return df.groupby(["year", "user_id"]).size().rename("n_items").reset_index()


def load_artists_top_n(max_n=100, path=ARTIST_FILE):
    """Read the whole artist file and keep only each listener-year's max_n largest shares:
    all the log-logistic regression needs. Columns year, user_id, share."""
    df = pd.read_parquet(path, columns=["year", "user_id", "share"])
    return (df.sort_values("share", ascending=False)
            .groupby(["year", "user_id"]).head(max_n).reset_index(drop=True))


# ---------------------------------------------------------------------------
# Counting items per listener-year
# ---------------------------------------------------------------------------

def n_to_cover(df, target=0.5):
    """Per listener-year: the smallest number of items (largest share first) whose shares add up
    to at least `target` of the listens. The measured counterpart of the fitted c at target = 0.5.
    Returns one row per (year, user_id) with the column n."""
    d = df.sort_values(["year", "user_id", "share"], ascending=[True, True, False])
    cum = d.groupby(["year", "user_id"])["share"].cumsum()
    # n = number of items still below the target, plus the one that reaches it
    below = (cum < target - 1e-12).groupby([d["year"], d["user_id"]]).sum()
    return (below + 1).rename("n").reset_index()


def count_items(df, years):
    """Number of different items (artists or genres) per listener per year: one row per (year, user_id)."""
    return (df[df["year"].isin(years)]
            .groupby(["year", "user_id"]).size()
            .rename("n_items").reset_index())


# ---------------------------------------------------------------------------
# Log-logistic regression of the cumulative top-n coverage
# ---------------------------------------------------------------------------

def log_logistic(n, k, c):
    """Share covered by the top n items: n^k / (c^k + n^k). c = n at 50 % coverage, k = steepness."""
    return n**k / (c**k + n**k)


def make_log_logistic_regression(df, years, max_n=100):
    """Fit the log-logistic curve to every listener's cumulative top-n coverage.

    df needs the columns year, user_id, share.
    Returns a dict with the points used, the fitted k and c, and the evaluation per year.
    """
    d = df[df["year"].isin(years)].copy()

    # Rank items per user-year (largest share first) and take the cumulative share
    d = d.sort_values(["year", "user_id", "share"], ascending=[True, True, False])
    d["n"] = d.groupby(["year", "user_id"]).cumcount() + 1
    d["cum_pct"] = d.groupby(["year", "user_id"])["share"].cumsum()
    d = d[d["n"] <= max_n]

    # Fit cum_pct = n^k / (c^k + n^k) with nonlinear least squares (k and c kept positive)
    n_vals = d["n"].values.astype(float)
    (k, c), _ = curve_fit(log_logistic, n_vals, d["cum_pct"].values, p0=[1, 2],
                          bounds=([1e-6, 1e-6], [np.inf, np.inf]))
    d["pred"] = log_logistic(n_vals, k, c)

    def evaluate(g):
        resid = g["cum_pct"] - g["pred"]
        r, _ = stats.pearsonr(g["cum_pct"], g["pred"])
        return pd.Series({
            "listeners": len(g[["year", "user_id"]].drop_duplicates()),
            "entries": len(g),
            "MSE": np.mean(resid ** 2),
            "MAE": np.mean(np.abs(resid)),
            "r": r,
            "R2": 1 - np.sum(resid ** 2) / np.sum((g["cum_pct"] - g["cum_pct"].mean()) ** 2),
        })

    evaluation = pd.DataFrame({year: evaluate(g) for year, g in d.groupby("year")}).T
    evaluation.loc["all"] = evaluate(d)

    print(f"Fitted model: cum_pct = n^{k:.3f} / ({c:.3f}^{k:.3f} + n^{k:.3f})")
    return {"points": d, "k": k, "c": c, "years": list(years), "max_n": max_n,
            "evaluation": evaluation}


def log_logistic_per_year(df, years, knee, max_n=100):
    """Fit the log-logistic curve separately for each year.

    Returns one row per year: listeners, k, c (= n where the fit covers 50 % of listens),
    the share covered by the top `knee` items according to the fit, and the fit's MSE, MAE and R2.
    """
    rows = {}
    for year in years:
        if not (df["year"] == year).any():
            continue
        fit = make_log_logistic_regression(df, [year], max_n)
        ev = fit["evaluation"].loc[year]
        rows[year] = {"listeners": int(ev["listeners"]), "k": fit["k"], "c": fit["c"],
                      f"top_{knee}_pct": 100 * log_logistic(knee, fit["k"], fit["c"]),
                      "MSE": ev["MSE"], "MAE": ev["MAE"], "R2": ev["R2"]}
    return pd.DataFrame(rows).T.rename_axis("year")


def plot_log_logistic_fit(result, item_label="genres", filename=None, knee=None):
    """Scatter of every listener's cumulative coverage, coloured by year, with the fitted curve.
    With knee, the knee of the fitted curve is marked. With filename, the chart is also saved
    to Output/<filename>."""
    d, k, c, max_n, years = result["points"], result["k"], result["c"], result["max_n"], result["years"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for year, g in d.groupby("year"):
        ax.scatter(g["n"], g["cum_pct"], s=4, alpha=0.15,
                   label=f"{year} ({g['user_id'].nunique()} listeners)")
    n_line = np.arange(1, max_n + 1)
    ax.plot(n_line, log_logistic(n_line, k, c), color="black", lw=2,
            label=f"log-logistic fit: k = {k:.2f}, c = {c:.2f}")
    if knee is not None:
        f_knee = log_logistic(knee, k, c)
        ax.plot([knee, knee], [0, f_knee], color="red", ls="--", lw=1.5)
        ax.plot([1, knee], [f_knee, f_knee], color="red", ls="--", lw=1.5)
        ax.scatter([knee], [f_knee], color="red", s=60, zorder=5,
                   label=f"knee: n = {knee}, covers {f_knee:.0%}")
    ax.set_xlim(1, max_n)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(f"n (top-n {item_label})")
    ax.set_ylabel("Share of listens covered")
    ax.set_title(f"Cumulative {item_label[:-1]} coverage per listener, "
                 f"{years[0]}-{years[-1]}, with log-logistic fit")
    leg = ax.legend()
    for h in leg.legend_handles:
        h.set_alpha(1)
        if hasattr(h, "set_sizes"):   # same marker size for the year dots and the knee
            h.set_sizes([40])
    ax.grid(alpha=0.3)
    if filename:
        fig.savefig(f"Output/{filename}", dpi=150, bbox_inches="tight")
    plt.show()


def plot_difference_curve(result, item_label="genres"):
    """Kneedle difference curve of the fitted curve; returns the knee n."""
    k, c, max_n = result["k"], result["c"], result["max_n"]

    n_line = np.arange(1, max_n + 1)
    f_line = log_logistic(n_line, k, c)

    # Normalise both axes to [0, 1]; difference = how far the curve lies above y = x
    x_norm = (n_line - n_line.min()) / (n_line.max() - n_line.min())
    y_norm = (f_line - f_line.min()) / (f_line.max() - f_line.min())
    diff = y_norm - x_norm
    n_knee = int(n_line[np.argmax(diff)])

    kl = KneeLocator(n_line, f_line, curve="concave", direction="increasing", S=1.0)
    print(f"Knee of the log-logistic fit: n = {n_knee}, f({n_knee}) = {log_logistic(n_knee, k, c):.3f}, "
          f"max difference = {diff.max():.3f} (KneeLocator: n = {kl.knee})")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(n_line, f_line, color="black", lw=2, label=f"log-logistic fit (k = {k:.2f}, c = {c:.2f})")
    ax1.axvline(n_knee, color="red", ls="--", label=f"knee (n = {n_knee})")
    ax1.set_xlim(1, max_n); ax1.set_ylim(0, 1.05)
    ax1.set_xlabel(f"n (top-n {item_label})"); ax1.set_ylabel("Share of listens covered")
    ax1.set_title("Fitted curve with knee"); ax1.legend(); ax1.grid(alpha=0.3)

    # x-axis shown as n itself: x_norm is only n rescaled to [0, 1], so the shapes are unchanged
    ax2.plot(n_line, y_norm, label="normalised curve")
    ax2.plot([1, max_n], [0, 1], color="grey", ls=":", label="diagonal (y_norm = x_norm)")
    ax2.plot(n_line, diff, color="red", label="difference curve (y_norm − x_norm)")
    ax2.axvline(n_knee, color="red", ls="--", label=f"knee (n = {n_knee})")
    ax2.set_xlim(1, max_n); ax2.set_ylim(0, 1.05)
    ax2.set_xlabel(f"n (top-n {item_label})"); ax2.set_ylabel("normalised value")
    ax2.set_title("Normalised curve and difference curve"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    return n_knee


KNEE_FILE = "Output/knees.json"


def save_knees(genre_knee, artist_knee, path=KNEE_FILE):
    """Save the knees found in 01_Distrubution, so 04 and 05 use the same values."""
    with open(path, "w") as f:
        json.dump({"genres": int(genre_knee), "artists": int(artist_knee)}, f)
    print(f"Saved knees to {path}: {genre_knee} genres, {artist_knee} artists")


def load_knees(path=KNEE_FILE):
    """Read the knees saved by 01_Distrubution. Returns (genre knee, artist knee)."""
    with open(path) as f:
        knees = json.load(f)
    print(f"Knees from {path}: {knees['genres']} genres, {knees['artists']} artists")
    return knees["genres"], knees["artists"]


# ---------------------------------------------------------------------------
# Distribution of the number of different items per listener per year
# ---------------------------------------------------------------------------

def plot_item_count_distribution(df, years, item_label="artists", log_scale=False, bins=30):
    """Histogram of the number of different items per listener per year, all years in one plot,
    with a fitted Gaussian scaled to counts.

    Each listener in each year is one entry: a listener active in 2005, 2006 and 2007 gives three.
    log_scale=True fits the Gaussian to log10(number of items) (a log-normal fit) and
    draws the x-axis on a log scale, still labelled in number of items.
    """
    counts = count_items(df, years)
    n_items = counts["n_items"].values.astype(float)

    # Fit the Gaussian on the raw counts, or on log10 of them
    x = np.log10(n_items) if log_scale else n_items
    mu, sigma = stats.norm.fit(x)   # maximum likelihood: sample mean and std

    # Equal-width bins in x (in log10 space when log_scale)
    edges = np.linspace(x.min(), x.max(), bins + 1)
    bin_width = edges[1] - edges[0]
    xs = np.linspace(edges[0], edges[-1], 300)
    curve = stats.norm.pdf(xs, mu, sigma) * len(x) * bin_width   # density -> expected count per bin

    fig, ax = plt.subplots(figsize=(10, 6))
    if log_scale:
        ax.hist(n_items, bins=10**edges, alpha=0.6, edgecolor="white",
                label=f"listeners per year (n = {len(x)})")
        ax.plot(10**xs, curve, color="red", lw=2,
                label=f"Gaussian on log10: μ = {mu:.2f} (≈ {10**mu:.0f} {item_label}), σ = {sigma:.2f}")
        ax.axvline(10**mu, color="red", ls="--", lw=1)
        ax.set_xscale("log")
    else:
        ax.hist(n_items, bins=edges, alpha=0.6, edgecolor="white",
                label=f"listeners per year (n = {len(x)})")
        ax.plot(xs, curve, color="red", lw=2, label=f"Gaussian: μ = {mu:.0f}, σ = {sigma:.0f}")
        ax.axvline(mu, color="red", ls="--", lw=1)

    ax.set_xlabel(f"Different {item_label} in the year" + (" (log scale)" if log_scale else ""))
    ax.set_ylabel("Number of listeners")
    ax.set_title(f"Different {item_label} listened to per user {years[0]}-{years[-1]}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.show()

    _, p = stats.shapiro(x)
    return pd.Series({"entries": len(x), "unique listeners": counts["user_id"].nunique(),
                      "mean": mu, "std": sigma, "median": np.median(x),
                      "skew": stats.skew(x), "shapiro_p": p})


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------

def find_outliers_iqr(df, years, k=1.5):
    """Flag listener-years whose number of different items lies outside the Tukey fences
    Q1 - k * IQR (lower) and Q3 + k * IQR (upper), computed over all listener-years in `years`.
    Raw counts, fences pooled over the years: used in 02 only to show why this is not enough
    (the lower fence falls below 0). The outlier table used everywhere comes from iqr_outlier_table.

    Returns (counts with 'low', 'high' and 'outlier' columns,
             (lower fence, upper fence), the set of user_ids to drop).
    """
    counts = count_items(df, years)
    q1, q3 = counts["n_items"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr

    counts["low"] = counts["n_items"] < lower
    counts["high"] = counts["n_items"] > upper
    counts["outlier"] = counts["low"] | counts["high"]
    drop_users = set(counts.loc[counts["outlier"], "user_id"])

    print(f"Q1 = {q1:.0f}, Q3 = {q3:.0f}, IQR = {iqr:.0f}")
    print(f"Lower fence = {lower:.0f}: {counts['low'].sum()} listener-years below")
    print(f"Upper fence = {upper:.0f}: {counts['high'].sum()} listener-years above")
    print(f"{counts['outlier'].sum()} of {len(counts)} listener-years are outliers, "
          f"from {len(drop_users)} of {counts['user_id'].nunique()} listeners")
    return counts, (lower, upper), drop_users


OUTLIER_TABLE = "Output/iqr_outliers.csv"


def iqr_outlier_table(counts, per_year=True, log_scale=True, k=1.5):
    """Tukey fences (Q1 - k*IQR, Q3 + k*IQR) on the number of different items per listener-year.

    counts: output of count_items (one row per year, user_id with n_items).
    per_year=True: fences computed within each year, so a listener is only compared with
                   the listeners of the same year. False: one pair of fences for all years.
    log_scale=True: fences computed on log10(n_items), which is roughly symmetric, so the
                    lower fence can also flag listeners with very few items.
    Returns counts with the columns lower, upper (fences in number of items), low, high, outlier.
    """
    t = counts.copy()
    x = np.log10(t["n_items"]) if log_scale else t["n_items"].astype(float)
    groups = x.groupby(t["year"]) if per_year else x.groupby(np.zeros(len(t)))
    q1 = groups.transform(lambda v: v.quantile(0.25))
    q3 = groups.transform(lambda v: v.quantile(0.75))
    lower, upper = q1 - k * (q3 - q1), q3 + k * (q3 - q1)

    t["low"], t["high"] = x < lower, x > upper
    t["outlier"] = t["low"] | t["high"]
    # Report the fences in number of items, also when they were computed on log10
    t["lower"] = 10**lower if log_scale else lower
    t["upper"] = 10**upper if log_scale else upper
    return t


def compare_outlier_methods(counts, k=1.5):
    """Outlier listener-years per year for the four variants (pooled / per-year, raw / log10)."""
    cols = {}
    for per_year in (False, True):
        for log_scale in (False, True):
            t = iqr_outlier_table(counts, per_year, log_scale, k)
            name = f"{'per-year' if per_year else 'pooled'}, {'log10' if log_scale else 'raw'}"
            cols[name] = t.groupby("year")["outlier"].sum()
    table = pd.DataFrame(cols)
    table.insert(0, "listener-years", counts.groupby("year").size())
    table.loc["all"] = table.sum()
    return table


def save_outlier_table(table, path=OUTLIER_TABLE):
    """Save only the flagged listener-years: year, user_id, n_items, lower, upper, low, high."""
    out = table.loc[table["outlier"], ["year", "user_id", "n_items", "lower", "upper", "low", "high"]]
    out.to_csv(path, index=False)
    print(f"Saved {len(out)} outlier listener-years ({out['user_id'].nunique()} listeners) to {path}")
    return out


def drop_outliers(df, path=OUTLIER_TABLE, whole_user=False):
    """Remove the listener-years listed in the outlier table from df (needs year and user_id).

    whole_user=True removes every year of a listener flagged in any year, for analyses that
    follow the same listeners across years.
    """
    out = pd.read_csv(path, usecols=["year", "user_id"])
    if whole_user:
        keep = ~df["user_id"].isin(out["user_id"])
    else:
        flagged = pd.MultiIndex.from_frame(out)
        keep = ~pd.MultiIndex.from_frame(df[["year", "user_id"]]).isin(flagged)
    print(f"drop_outliers: removed {(~keep).sum()} of {len(df)} rows")
    return df[keep]


def plot_outlier_overview(table, item_label="artists"):
    """Every listener-year as a dot (log scale), outliers in red, with the fences per year."""
    fig, ax = plt.subplots(figsize=(14, 6))
    rng = np.random.default_rng(0)                       # fixed seed: same jitter every run
    jitter = rng.uniform(-0.3, 0.3, len(table))          # spread the dots of one year sideways
    ok, out = ~table["outlier"], table["outlier"]
    ax.scatter(table.loc[ok, "year"] + jitter[ok], table.loc[ok, "n_items"], s=3, alpha=0.2,
               color="tab:blue", label=f"kept (n = {ok.sum()})")
    ax.scatter(table.loc[out, "year"] + jitter[out], table.loc[out, "n_items"], s=6, alpha=0.7,
               color="tab:red", label=f"outliers (n = {out.sum()})")
    f = table.groupby("year")[["lower", "upper"]].first()
    ax.hlines(f["upper"], f.index - 0.4, f.index + 0.4, color="black", lw=1.5, label="fences")
    ax.hlines(f["lower"].clip(lower=1), f.index - 0.4, f.index + 0.4, color="black", lw=1.5)
    ax.set_yscale("log")
    ax.set_xticks(f.index)
    ax.set_xticklabels(f.index, rotation=45)
    ax.set_xlabel("Year")
    ax.set_ylabel(f"Different {item_label} in the year (log scale)")
    ax.set_title(f"Different {item_label} per listener per year, IQR outliers")
    ax.legend(markerscale=3)
    ax.grid(alpha=0.3)
    plt.show()


def plot_outliers_iqr(counts, fences, years, item_label="artists", bins=30):
    """Histogram of different items per listener per year; outliers in red, both fences marked."""
    lower, upper = fences
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist([counts.loc[~counts["outlier"], "n_items"], counts.loc[counts["outlier"], "n_items"]],
            bins=bins, stacked=True, color=["tab:blue", "tab:red"], alpha=0.7, edgecolor="white",
            label=[f"kept (n = {(~counts['outlier']).sum()})",
                   f"outliers (n = {counts['outlier'].sum()})"])
    ax.axvline(upper, color="red", ls="--", label=f"upper fence Q3 + 1.5·IQR = {upper:.0f}")
    if lower > 0:
        ax.axvline(lower, color="darkred", ls=":", label=f"lower fence Q1 - 1.5·IQR = {lower:.0f}")
    else:
        ax.plot([], [], " ", label=f"lower fence Q1 - 1.5·IQR = {lower:.0f} (below 0, removes nothing)")
    ax.set_xlabel(f"Different {item_label} in the year")
    ax.set_ylabel("Number of listeners")
    ax.set_title(f"Different {item_label} listened to per user {years[0]}-{years[-1]}, Tukey fences")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.show()


# ---------------------------------------------------------------------------
# Charts of one value per year
# ---------------------------------------------------------------------------

GENRE_COLOR, ARTIST_COLOR = "#257de0", "#f47230"
TEXT_COLOR, GRID_COLOR, REFERENCE_COLOR = "#191919", "#e5e5e5", "#999999"


def plot_year_line(values, color, title, ylabel, fmt, filename=None, ylim=None,
                   reference=None, reference_label=None, label=None):
    """One value per year as a 2 px line with markers; first and last values labelled.

    reference: optional second series (e.g. the main data) drawn as a grey dashed line to compare with.
    filename: saved to Output/<filename> when given.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    if reference is not None:
        ax.plot(reference.index, reference.values, color=REFERENCE_COLOR, lw=2, ls="--",
                label=reference_label)
    ax.plot(values.index, values.values, color=color, lw=2, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5, label=label)
    for year in (values.index[0], values.index[-1]):
        ax.annotate(fmt.format(values[year]), (year, values[year]), textcoords="offset points",
                    xytext=(0, 10), ha="center", color=TEXT_COLOR, fontsize=10)
    ax.set_xticks(values.index)
    ax.set_xticklabels(values.index, rotation=45)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=TEXT_COLOR)
    if reference is not None:
        ax.legend(frameon=False)
    ax.grid(axis="y", color=GRID_COLOR)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    plt.tight_layout()
    if filename:
        fig.savefig(f"Output/{filename}", dpi=150)
    plt.show()
