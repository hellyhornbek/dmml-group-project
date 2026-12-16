# RQ3 (Johan)

Notebooks for research question 3, numbered in the order to run them (step 1 is in the Pre-Processing folder). They use two data sets, both saved in `Processed Data/`:

| File | One row per |
|---|---|
| `session_listens_bucket_00_04_2023.parquet` | listen that is part of a listening session |
| `session_features_bucket_00_04_2023.csv` | session, with the session features |

The data files are too large for git (see `.gitignore`), so each person makes them on their own computer. Make them in this order: the features are made from the session listens.

## 1. Make the session listens (Pre-Processing notebook)

In [`../Pre-Processing/Pre-Processing.ipynb`](../Pre-Processing/Pre-Processing.ipynb) (setup and paths: see the README in the Pre-Processing folder):

1. In section 1 (Settings) set `OWNER = "Johan"`, `YEARS = [2023]` and `SPLIT = range(0, 5)`, and run the cell.
2. Run section 5 (Run the sessions table). Sections 2-4 are not needed for RQ3.

**Result:** `session_listens_bucket_00_04_2023.parquet`, and a `_settings.txt` with the settings used. The RQ3 notebooks only read the parquet file, so `csv = False` in section 1 is enough: with `csv = True` a large `.csv` copy (about 440 MB) is also written, which can be deleted.

## 1b. Quick check: the 30-minute session gap (optional)

[`00_session_gap_experiment.ipynb`](00_session_gap_experiment.ipynb) (under 1 minute) makes the sessions with a gap of 15, 30 and 45 minutes and compares the numbers. It needs the raw extract (set `EXTRACT_PATH` in its first code cell) but not MusicBrainz, and uses the steps of `Pre-Processing/Scripts/sessions.py` itself. Helpers: [`src/session_gap.py`](src/session_gap.py). The result table is saved as `Results/00_session_gap_experiment/session_gap.csv` (not in git).

## 2. Make the session features

Run all cells of [`01_session_features.ipynb`](01_session_features.ipynb) in this folder. It reads the session listens file and writes `session_features_bucket_00_04_2023.csv`. Each feature is explained in the notebook. Rerunning overwrites the file.

## 3. Check the data (optional)

[`02_data_overview.ipynb`](02_data_overview.ipynb) shows the key numbers, columns and first rows of both files. If a file is missing, it says which notebook makes it.

## 4. Experiment: which features to cluster on?

Run all cells of [`03_feature_experiment.ipynb`](03_feature_experiment.ipynb) (about 8 minutes). It repeats the clustering for a base, E0 (`repeat_share`, `artist_share`), and four variations: E1 `album_share` instead of `artist_share`, E2 E0 + `album_share`, E3 E0 + `n_listens`, and E4 E0 + `n_genres` (only sessions where at least half the listens have a genre). For each it compares the chosen K, the silhouette score, how alike the clusters are to E0's (adjusted Rand index) and whether K holds across random seeds. The scenarios are set in the notebook's first code cell; the steps are in [`src/feature_experiment.py`](src/feature_experiment.py). Tables and figures for the report are saved in `Results/03_feature_experiment/` (not in git, see `.gitignore`: rerun the notebook to make them).

## 5. Cluster the sessions and describe the clusters

Run all cells of [`04_kmeans_clustering.ipynb`](04_kmeans_clustering.ipynb) (about 1 minute). It needs both data files. It clusters the sessions with K-means on `repeat_share` and `artist_share` with K = 3 (E0 and K chosen in step 4, checked once more with the elbow method), and names the clusters **focused**, **repeat** and **exploring**. It then describes them: a 2D scatter plot, the features K-means did not use, a typical session from each cluster, the genres played in each, and how the types are spread over the users. It writes `session_clusters_k3_bucket_00_04_2023.csv` (`session_id`, `user_id`, `cluster`, `cluster_name`). Settings are in its first code cell; the steps are in [`src/kmeans_elbow.py`](src/kmeans_elbow.py) and [`src/describe_clusters.py`](src/describe_clusters.py).

## 6. Experiment: which model predicts the next listen?

Run all cells of [`05_next_listen_experiment.ipynb`](05_next_listen_experiment.ipynb) (about 3 minutes). It needs both data files. After the first 5 listens of a session, the task is to predict for every following listen what kind of step it is: **repeat** (a track already played in the session), **same album**, **same artist** (another album) or **switch** (another artist), knowing only the listens already played. Sessions are split by the month they start in: January-July to fit, August-September to choose, October-December for the final test (only used in step 7). The notebook builds the examples, gives each the session type of step 5 from the listens so far (K-means refitted on the training months only), and compares a baseline (the same class as the last step) with logistic regression and gradient boosting on the validation months. Gradient boosting is chosen. Tables and figures are saved in `Results/05_next_listen_experiment/` (not in git).

## 7. The chosen model on the test months

Run all cells of [`06_next_listen_model.ipynb`](06_next_listen_model.ipynb) (about 1.5 minutes). It fits gradient boosting with the settings chosen in step 6 (fixed in its first code cell) on January-September, scores it once on October-December against the baseline, and shows which classes it gets right, how the scores change with the number of listens known and with the session type, and which features it relies on. Tables and figures for the report are saved in `Results/06_next_listen_model/` (not in git).

The steps of both notebooks are in [`src/next_listen.py`](src/next_listen.py); `build_examples` makes the same examples for both.

## Other years or buckets

The file names come from `YEARS` and `SPLIT`: for example, `YEARS = [2024]` and `SPLIT = range(0, 10)` give `session_listens_bucket_00_09_2024`. With other settings, change `INPUT`/`OUTPUT` in `01_session_features.ipynb`, `SESSIONS_FILE`/`FEATURES_FILE` in `02_data_overview.ipynb`, and the file names in the first code cell of 03-06 to the new names.

## Reading the files in pandas

The session listens are a parquet file: read them with `pd.read_parquet(path)`. Parquet stores missing values as missing, so nothing more is needed.

The tables the notebooks write (`session_features_...`, `session_clusters_...`) are CSV files. Read them with `keep_default_na=False, na_values=[""]`:

```python
df = pd.read_csv(path, keep_default_na=False, na_values=[""])
```

By default pandas reads text such as `None`, `NULL` or `N/A` as missing, and those are real artist, track and album names in this data.
