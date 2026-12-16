# RQ4 (Esraa): listener types from *how* people listen

**Research question:** can ListenBrainz users be divided into listener types based on *how* they listen (not *what* they listen to)?

**Data:** the group's shared listens table (`../Pre-Processing/Pre-Processing.ipynb`, `OWNER = "Esraa"`, `YEARS = [2025]`, `SPLIT = range(0, 20)`). Development users: buckets 0-9. Validation users: buckets 10-19, never used to build anything.

## The red thread

| step | notebook | what it does | key result |
|---|---|---|---|
| 1 | `00_EDA` | describes the listens; each finding motivates a feature choice | counts grow with volume → entropies on fixed draws |
| 2 | `01_User_features` | 8 features per user (exploration, repetition, breadth, mainstreaminess, listening mode, session length) + data-quality features | `median_session_listens` linked to volume → left out |
| 3 | `02_User_cleaning` | removes users with impossible data (3 rules) | 23 of 922 users removed (2.5%) |
| 4 | `03_Clustering` | **starting model**: k-means on all 7 features; method comparison; shuffled baseline | K = 3, silhouette 0.17: weak clusters |
| 5 | `04_Validation` | the 7-feature clusters on the validation users | same sizes and silhouette, but profiles differ up to 0.9 SD and the validation users prefer K = 2 |
| 6 | `05_Feature_experiments` | supervision feedback: single features → **7 → 5 → 3 features** → **final model** → validation | 3 features, K = 3 chosen by the data, silhouette 0.34 |

**From 7 to 3 features (in `05`):**
- `niche_share` and `back_to_back_repeat` hardly differ between clusters (noise): dropping them raises the silhouette (0.17 → 0.24) and the gap above chance (0.05 → 0.08) → **5 features**.
- `new_artist_share` and `artist_entropy` overlap (ρ = 0.63) but are not redundant: each adds structure.
- `album_continuity`, `artist_entropy` and `new_artist_share` make the clusters → **final model, K = 3**: familiar/narrow listeners, broad playlist/shuffle listeners, album explorers.

**Helper functions:** `common.py` holds all the code: first the helpers every notebook uses (loading, DuckDB, preparation, k-means, shuffled baseline, type names and chart style), then one part per notebook (00 to 05: the EDA sections, the SQL of every feature, the cleaning rules, the clustering, the validation and the feature experiments). Every notebook starts with `from common import *`; the settings stay in the notebooks, so each cell is a short call with its result and text.

**Run order:** `00` → `01` → `02` → `03` → `05` (and `04`). For the validation users, run `01` with `BUCKETS = list(range(10, 20))` and `02` with `BUCKETS = (10, 19)` first. Every output file in `Processed Data/` has the year and buckets in its name.

**Read the CSVs with** `pd.read_csv(path, keep_default_na=False, na_values=[""])`: names like `None` or `NULL` are real artist and track names.
