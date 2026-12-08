"""
next_listen.py - predict what kind of step the next listen in a session is.

Used by 05_next_listen_experiment.ipynb (choose the model) and 06_next_listen_model.ipynb (the chosen
model on the test months). Both start from the same examples:

    from src.next_listen import build_examples, ...

    listens, examples, periods, centres = build_examples(LISTENS_FILE, FEATURES_FILE, MIN_KNOWN,
                                                         TRAIN_MONTHS, VAL_MONTHS, TEST_MONTHS)

build_examples runs these steps, which can also be called one by one:

    listens  = label_transitions(load_listens(LISTENS_FILE))   # a label for every listen after the first
    examples = prefix_features(listens, MIN_KNOWN)            # one row per "known so far -> next step"
    examples, periods = add_period(examples, TRAIN_MONTHS, VAL_MONTHS, TEST_MONTHS)
    scaler, km, centres = fit_session_clusters(FEATURES_FILE, train_session_ids)
    examples["cluster"] = assign_clusters(examples, scaler, km)

The four classes, checked in this order (the first that holds is the label):

    repeat       the track was already played earlier in this session
    same_album   same artist and same album as the previous listen
    same_artist  same artist as the previous listen, another album
    switch       another artist than the previous listen

Every feature of an example is computed only from the listens already played: the model never
sees the next listen, nor anything later in the session.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.describe_clusters import NAMES as CLUSTER_NAMES, name_clusters
from src.kmeans_elbow import BLUE, CLUSTER_COLOURS, TEXT, TEXT_SOFT, _style, finish, fit_kmeans

CLASSES = ["repeat", "same_album", "same_artist", "switch"]
CLASS_COLOURS = dict(zip(CLASSES, CLUSTER_COLOURS[:4]))   # fixed: one colour per class in every plot

CLUSTER_FEATURES = ["repeat_share", "artist_share"]   # what K-means clusters on (E0, see 03 and 04)

# the model's inputs: categorical (a label or a cluster number) and numeric
CATEGORICAL = ["last_1", "last_2", "last_3", "cluster"]
NUMERIC = (["n_known", "repeat_share", "artist_share", "album_share"]
           + [f"share_{c}" for c in CLASSES]
           + ["label_run", "artist_run", "album_run", "album_tracks"])


# ------------------------------------------------------------------
#  Data and labels
# ------------------------------------------------------------------

def load_listens(path):
    """The session listens, sorted by session and position."""
    cols = ["session_id", "user_id", "position_in_session", "listen_time_utc",
            "artist_title", "track_title", "album_title"]
    df = pd.read_parquet(path, columns=cols)
    df = df.sort_values(["session_id", "position_in_session"]).reset_index(drop=True)
    print(f"{len(df):,} listens in {df['session_id'].nunique():,} sessions from {df['user_id'].nunique():,} users")
    return df


def label_transitions(df):
    """Add `new_session` (first listen of a session) and `label`: the class (0-3, see CLASSES) of the
    step from the previous listen to this one, -1 for the first listen of a session.

    A track is the same track when artist and title are the same (as for repeat_share in 01).
    A listen without an album never counts as the same album."""
    df = df.copy()
    df["new_session"] = df["session_id"].ne(df["session_id"].shift())
    seen = df.duplicated(["session_id", "artist_title", "track_title"])           # played before in this session
    same_artist = df["artist_title"].eq(df["artist_title"].shift()) & ~df["new_session"]
    same_album = same_artist & df["album_title"].notna() & df["album_title"].eq(df["album_title"].shift())
    label = np.select([seen, same_album, same_artist], [0, 1, 2], 3)
    df["label"] = np.where(df["new_session"], -1, label).astype("int8")
    return df


def _run_length(df, changes):
    """How many listens in a row, ending at this one, since the last `changes` (or session start)."""
    run_id = (changes | df["new_session"]).cumsum()
    return df.groupby(run_id).cumcount() + 1


def prefix_features(df, min_known=5):
    """One row per example: the session after listen i (the features), and the label of listen i + 1
    (the target `y`). Only listens i >= min_known that are not the last of their session give an example.

    n_known          listens played so far (i)
    repeat_share     share of those listens that replay a track already played (as in 01, but so far)
    artist_share     different artists per listen so far
    album_share      different albums per listen so far
    share_<class>    share of the steps so far that were of each class
    last_1..3        class of the last three steps (last_1 = the step to the current listen)
    label_run        how many steps in a row have had the class of the last step
    artist_run       listens in a row by the current artist
    album_run        listens in a row from the current album (a step of another class ends the run)
    album_tracks     different tracks of the current album played so far in the session (0 = no album)
    """
    s = df["session_id"]
    n = df.groupby(s, sort=False).cumcount() + 1

    track_first = ~df.duplicated(["session_id", "artist_title", "track_title"])
    artist_first = ~df.duplicated(["session_id", "artist_title"])
    album_first = ~df.duplicated(["session_id", "artist_title", "album_title"]) & df["album_title"].notna()

    out = pd.DataFrame({"session_id": s, "user_id": df["user_id"], "n_known": n})
    out["repeat_share"] = 1 - track_first.groupby(s).cumsum() / n
    out["artist_share"] = artist_first.groupby(s).cumsum() / n
    out["album_share"] = album_first.groupby(s).cumsum() / n

    steps = (n - 1).replace(0, np.nan)            # the first listen has no step before it
    for k, c in enumerate(CLASSES):
        out[f"share_{c}"] = (df["label"] == k).groupby(s).cumsum() / steps

    by_session = df["label"].groupby(s)
    out["last_1"] = df["label"]
    out["last_2"] = by_session.shift(1)
    out["last_3"] = by_session.shift(2)

    out["label_run"] = _run_length(df, df["label"].ne(df["label"].shift()))
    out["artist_run"] = _run_length(df, df["artist_title"].ne(df["artist_title"].shift()))
    out["album_run"] = _run_length(df, df["label"].ne(1))
    album_key = [s, df["artist_title"], df["album_title"]]
    out["album_tracks"] = track_first.groupby(album_key, dropna=False).cumsum().where(df["album_title"].notna(), 0)

    out["y"] = by_session.shift(-1)              # the class of the next step: the target
    out["session_start"] = df.groupby(s)["listen_time_utc"].transform("first")

    keep = (n >= min_known) & out["y"].notna()
    out = out[keep].reset_index(drop=True)
    for c in ["last_1", "last_2", "last_3", "y"]:
        out[c] = out[c].astype("int8")
    print(f"{len(out):,} examples from {out['session_id'].nunique():,} sessions "
          f"(sessions with more than {min_known} listens; one example per listen after the first {min_known})")
    return out


def add_period(examples, train_months, val_months, test_months):
    """`period` = train / validation / test, from the month the session started in, so a session is
    never split over two periods and the test sessions all come after the training sessions."""
    month = examples["session_start"].dt.month
    period = np.select([month.isin(train_months), month.isin(val_months), month.isin(test_months)],
                       ["train", "validation", "test"], "unused")
    examples = examples.assign(period=pd.Categorical(period, ["train", "validation", "test", "unused"]))
    table = examples.groupby("period", observed=True).agg(sessions=("session_id", "nunique"), examples=("y", "size"))
    table["share_%"] = (table["examples"] / table["examples"].sum() * 100).round(1)
    return examples, table


def class_balance(examples):
    """Share of each class (in %) per period."""
    t = pd.crosstab(examples["period"], examples["y"], normalize="index") * 100
    t.columns = CLASSES
    return t.round(1)


# ------------------------------------------------------------------
#  Session type (the K-means clusters of 04), from the listens so far
# ------------------------------------------------------------------

def fit_session_clusters(features_file, train_sessions, k=3, random_state=42, n_init=10):
    """K-means on repeat_share and artist_share as in 04, but fitted on the training sessions only,
    so nothing from the validation and test months shapes the clusters. Returns the scaler and the
    model, renumbered 0 = focused, 1 = repeat, 2 = exploring."""
    feats = pd.read_csv(features_file, keep_default_na=False, na_values=[""])
    feats = feats[feats["session_id"].isin(set(train_sessions))]
    scaler = StandardScaler().fit(feats[CLUSTER_FEATURES])
    model = fit_kmeans(scaler.transform(feats[CLUSTER_FEATURES]), k, random_state, n_init)
    name_clusters(model, CLUSTER_FEATURES)
    centres = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=CLUSTER_FEATURES,
                           index=pd.Index(CLUSTER_NAMES, name="cluster")).round(3)
    print(f"K-means fitted on {len(feats):,} training sessions")
    return scaler, model, centres


def assign_clusters(examples, scaler, model):
    """The cluster of the nearest centre for the session so far (its prefix repeat_share and artist_share).
    The cluster can change during a session, as more listens are known."""
    return model.predict(scaler.transform(examples[CLUSTER_FEATURES])).astype("int8")


# ------------------------------------------------------------------
#  All data steps in one
# ------------------------------------------------------------------

def build_examples(listens_file, features_file, min_known, train_months, val_months, test_months,
                   k=3, random_state=42):
    """Load and label the listens, make one example per listen after the first `min_known`, give each
    a period (sessions starting in other months are dropped) and the session type so far, with K-means
    fitted on the training sessions only.

    Returns the labelled listens, the examples, the sessions and examples per period, and the
    cluster centres (in the original units)."""
    listens = label_transitions(load_listens(listens_file))
    examples = prefix_features(listens, min_known)
    examples, periods = add_period(examples, train_months, val_months, test_months)
    examples = examples[examples["period"] != "unused"].reset_index(drop=True)
    train_sessions = examples.loc[examples["period"] == "train", "session_id"].unique()
    scaler, model, centres = fit_session_clusters(features_file, train_sessions, k, random_state)
    examples["cluster"] = assign_clusters(examples, scaler, model)
    return listens, examples, periods, centres


# ------------------------------------------------------------------
#  Models
# ------------------------------------------------------------------

def baseline_predict(examples):
    """Baseline: the next step is of the same class as the last step."""
    return examples["last_1"].to_numpy()


def model_inputs(examples, use_cluster=True):
    """The columns the models see, with the categorical ones as pandas categories."""
    cats = [c for c in CATEGORICAL if use_cluster or c != "cluster"]
    X = examples[cats + NUMERIC].copy()
    for c in cats:
        X[c] = pd.Categorical(X[c], categories=range(4 if c.startswith("last") else 3))
    return X


def make_logreg(use_cluster=True, class_weight=None, C=1.0):
    """Multinomial logistic regression: the categorical inputs one-hot encoded, the numeric ones standardised."""
    cats = [c for c in CATEGORICAL if use_cluster or c != "cluster"]
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats),
                              ("num", StandardScaler(), NUMERIC)])
    return make_pipeline(prep, LogisticRegression(C=C, max_iter=500, class_weight=class_weight))


def make_hgb(max_leaf_nodes=31, learning_rate=0.1, class_weight=None, random_state=42):
    """Histogram gradient boosting (sklearn's LightGBM-like trees). It reads the pandas categories as
    categorical inputs. It stops adding trees when the score on a held-out 10% of the data stops improving."""
    return HistGradientBoostingClassifier(max_leaf_nodes=max_leaf_nodes, learning_rate=learning_rate,
                                          max_iter=500, early_stopping=True, class_weight=class_weight,
                                          categorical_features="from_dtype", random_state=random_state)


def scores(y, pred, proba=None):
    """Accuracy, macro F1 (the mean of the four class F1 scores, so every class counts the same),
    F1 per class, and log loss (only for models that give probabilities; lower is better)."""
    row = {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}
    for c, f in zip(CLASSES, f1_score(y, pred, average=None, labels=range(4))):
        row[f"f1_{c}"] = f
    row["log_loss"] = log_loss(y, proba, labels=range(4)) if proba is not None else np.nan
    return row


def scores_by(examples, y, preds, by, metric="macro_f1"):
    """Macro F1 (or accuracy, metric="accuracy") per value of the column `by` (e.g. n_known or cluster),
    for each model in `preds`."""
    score = (lambda t, p: f1_score(t, p, average="macro")) if metric == "macro_f1" else accuracy_score
    rows = []
    for value, idx in examples.groupby(by, observed=True).indices.items():
        row = {by: value, "examples": len(idx)}
        for name, pred in preds.items():
            row[name] = score(y[idx], pred[idx])
        rows.append(row)
    return pd.DataFrame(rows).set_index(by).round(3)


# ------------------------------------------------------------------
#  Plots
# ------------------------------------------------------------------

def plot_class_balance(balance, title="Class of the next step, per period (% of examples)", save_path=None):
    """Horizontal stacked bar per period: the share of each class."""
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(balance) + 1.6))
    left = np.zeros(len(balance))
    for c in CLASSES:
        vals = balance[c].to_numpy()
        ax.barh(balance.index.astype(str), vals, left=left, color=CLASS_COLOURS[c], edgecolor="white",
                linewidth=2, label=c, height=0.6)
        for i, (l, v) in enumerate(zip(left, vals)):
            if v >= 6:
                ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        left += vals
    _style(ax, title, "% of examples", "")
    ax.grid(False)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, labelcolor=TEXT)
    finish(fig, save_path)


def plot_confusion(y, pred, title, save_path=None):
    """Confusion matrix, each row divided by its total: of the steps of each true class, the % predicted as each class.
    The diagonal is the recall of each class."""
    cm = confusion_matrix(y, pred, labels=range(4), normalize="true") * 100
    fig, ax = plt.subplots(figsize=(6.5, 5))
    image = ax.imshow(cm, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#ffffff", BLUE]),
                      vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.0f}%", ha="center", va="center", color="white" if cm[i, j] > 55 else TEXT, fontsize=10)
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("predicted class", color=TEXT_SOFT)
    ax.set_ylabel("true class", color=TEXT_SOFT)
    ax.tick_params(length=0, colors=TEXT_SOFT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12)
    fig.colorbar(image, ax=ax, shrink=0.8, label="% of the true class")
    finish(fig, save_path)


MODEL_COLOURS = ["#9a9a9a", BLUE, "#f47230", "#00b894"]   # baseline gray, then the models in a fixed order


def plot_f1_per_class(table, title="F1 per class on the test months", save_path=None):
    """Grouped bars: F1 of each class (x) for each model (one bar per row of `table`)."""
    models = list(table.index)
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(CLASSES))
    for m, name in enumerate(models):
        vals = [table.loc[name, f"f1_{c}"] for c in CLASSES]
        bars = ax.bar(x + (m - (len(models) - 1) / 2) * width, vals, width * 0.92,
                      color=MODEL_COLOURS[m % len(MODEL_COLOURS)], label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT_SOFT)
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1)
    _style(ax, title, "class of the next step", "F1 (higher is better)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, labelcolor=TEXT)
    finish(fig, save_path)


def plot_by_position(table, models, title="Macro F1 by number of listens known (test months)", save_path=None):
    """Macro F1 against n_known, one line per model, with the number of examples as a light bar underneath."""
    fig, (ax, ax_n) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for m, name in enumerate(models):
        colour = MODEL_COLOURS[m % len(MODEL_COLOURS)]
        ax.plot(table.index, table[name], color=colour, linewidth=2, marker="o", markersize=5, label=name)
        ax.annotate(name, (table.index[-1], table[name].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    _style(ax, title, "", "macro F1")
    low = min(table[m].min() for m in models)
    ax.set_ylim(low - 0.04, None)                 # room under the lines for the legend
    ax.legend(loc="lower left", frameon=False, labelcolor=TEXT, ncol=len(models))
    ax_n.bar(table.index, table["examples"], color="#cfcfcf", width=0.7)
    _style(ax_n, "", "listens known so far (n_known)", "examples")
    ax_n.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax_n.set_xticks(table.index)
    finish(fig, save_path)


def plot_importance(importance, title="Permutation importance (drop in macro F1 when a feature is shuffled)", save_path=None):
    """Horizontal bars, largest on top, with the spread over the repeats as a thin line."""
    imp = importance.sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(imp) + 1.5))
    ax.barh(imp.index, imp["mean"], xerr=imp["std"], color=BLUE, height=0.6,
            error_kw={"ecolor": TEXT_SOFT, "elinewidth": 1})
    _style(ax, title, "drop in macro F1", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    finish(fig, save_path)
