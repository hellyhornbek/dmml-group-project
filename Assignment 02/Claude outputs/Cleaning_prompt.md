# Prompt: cleaning the ListenBrainz extract (DMML Assignment 2)

I need help with ONE part of a university data mining project: **cleaning the data, including anomaly detection**.
The personality-type features and the clustering are done in a separate chat. Do not work on them here.
I write and run all code myself in Jupyter notebooks; you guide me step by step.

Attached: the assignment, lecture 4 (Data Preprocessing and Feature Engineering), lecture 12 (Anomaly Detection),
and my notebooks `01_Look_at_raw_data.ipynb` and `02_Remove_duplicates.ipynb`.
Check everything against lectures 4 and 12, and use methods from the slides where possible.

## Why the cleaning matters
My research question is "Can we divide users into musical personality types based on HOW they listen?".
A groupmate (Emil) clusters the same users on WHAT they listen to (genre). The cleaning decides which users and
years both of us use, so both parts must use the same cleaned list.

## The data
- ListenBrainz listens: 1,462,060,308 listens, 13,515 users, years 2002–2026 (2026 ends on 1 November).
  755 Parquet files (133 GB), read with DuckDB. One row per listen.
- Path: `C:/Users/esraa/Documents/SD3Github/altExtract/Extract/extract/year=*/part-*.parquet`.
  Only `part-*.parquet` files are data; hidden macOS files `._part-*.parquet` must be ignored.
  Each file is a time slice with thousands of users, so a per-user query reads all files of the years it needs.
- Every user has at least 5 consecutive years with 2,000–40,000 listens, and no year above 40,000.
  The extract also holds the users' other years, which can be small: 28,778 of the 170,653 user-years have
  fewer than 2,000 listens.
- Columns (type): user_id (BIGINT), ts (BIGINT, unix seconds, UTC), year (SMALLINT), artist_name, track_name,
  release_name, source, music_service (VARCHAR), tracknumber (INTEGER), duration_ms, ms_played (BIGINT),
  is_dup (BOOLEAN), plus MusicBrainz ids, isrc, spotify_id, origin_url, extra_json (not used).
- `is_dup` marks exact repeats (same user, second, artist and track): 12,684,853 rows (0.87%).

## Already done (notebook 01, looking at the raw data)
- `tracknumber` is filled for at most 40% of listens in any year. `release_name` is filled 94%+ from 2009,
  but only 6–75% in 2005–2008. `duration_ms`/`ms_played` are sparse and not used.
- About two thirds of all listens were imported: Last.fm importers (36.9% + 11.7%), ListenBrainz Archive
  Importer (18.0%); 24.0% have no source. So the same listen can appear twice, a few seconds apart, if a user
  imported a history AND scrobbled directly. `is_dup` does not catch that.
- After removing `is_dup`: 141,690 user-years have 2,000–40,000 listens; 12,490 users have at least 3 usable
  years under the rules below (with 2026 excluded).
- Notebook 02 makes the view `listens_dedup` (= listens without `is_dup` rows) and counts duplicates per source.
  Its near-duplicate section is still empty.

## Decisions already made
1. **Clean the whole extract, but never write a cleaned copy of it.** The raw Parquet files are never changed.
   Clean data = the raw files + rules applied while reading (DuckDB views), plus a few small saved tables.
2. **Exact duplicates:** leave out rows with `is_dup = True`.
3. **Anomaly detection:** LOF (lecture 12) per user-year, only on the user-years with 2,000–40,000 listens
   (the only years that are used). Four features, describing what a human can't do:
   listens per active day, busiest day, share of active days, spread of listens over the 24 hours.
   Time of day may be used here (cleaning only), never in the personality features.
   The 24-hour spread must not depend on the time zone (e.g. entropy over 24 hourly bins, or the number of
   hours with listens), because users' time zones are unknown.
4. **Year rules** (for which user-years are used later):
   a year counts if it has 2,000–40,000 listens after cleaning; a year is usable only if the 2 years before it
   also count; a user is kept if they have at least 3 usable years.
5. **Small saved tables**, in `Assignment 02/Esraa/output/`:
   - `user_year_lof.parquet` (one row per user-year: the 4 LOF features + LOF score)
   - `keep_user_years.csv` (the user-years we keep)

   The cleaning ends with a view `listens_clean` = listens without `is_dup`, only kept user-years
   (plus anything decided about near-duplicates). The feature notebooks read only from `listens_clean`.
6. **Notebooks:** `02_Remove_duplicates.ipynb` (exists), `03_Anomaly_detection_LOF.ipynb`,
   `04_Users_and_years.ipynb`.

## Still open (help me decide when the data is there)
- **Drop rule after LOF:** drop the whole user, or only the flagged year? Decide after seeing how many users
  each rule removes. I lean towards the whole user; if that removes a lot (e.g. more than 10%), we look again.
- **Near-duplicates:** count listens of the same user and track less than 60 seconds apart, split by whether
  the `source` differs; then decide whether to remove them.
- **2026:** treat it as a normal year (it ends on 1 November)? That would bring back about 1,000 users.

## Checklist: lecture 4 and lecture 12 (cleaning only)
Check every row against the slides, correct what is wrong, and add a column **"Planned step"** saying in which
notebook each row gets done, or why it stays Not done. Add rows I missed. After each finished step, show only
the rows that changed status.

| # | Topic | Status | Notes | Risk |
|---|---|---|---|---|
| L4-1 | Workflow order: collect, clean, integrate, encode/scale, engineer, select | Partly done | Collection and profiling done. Cleaning next. | Scaling before anomalies are found lets them inflate the mean and standard deviation. |
| L4-2 | Profiling (types, missing values, consistency; data quality incl. timeliness) | Done | Notebook 01. 2026 is a partial year (see Still open). | Not checked yet: empty artist/track names, impossible timestamps (e.g. 1970 or in the future). |
| L4-3 | Common data problems | Partly done | Found: is_dup, sparse columns, importer-dominated sources, macOS files, sparse release_name before 2009. | Problems not found yet (import artefacts) bias the features. |
| L4-4 | Missing data (deletion, mean/KNN imputation) | Decided | No imputation at listen level; mostly-empty columns are not used. | How often a field is filled depends on the source app. |
| L4-6 | Outliers with z-score / IQR | Not done | Possible univariate cross-check of the LOF features, after a log transform. | On skewed counts they flag many real heavy listeners. |
| L4-7 | Removing duplicates | Partly done | Exact: rule `NOT is_dup` (notebook 02). Near-duplicates: to count. | Near-duplicates from two importers inflate counts and repeat features. |
| L4-8 | Data integration and consistency across sources | Not done | Listens come from many apps/importers with different conventions (what is filled, start vs. end timestamp). Both group parts must use the same cleaned user list. | Source differences can look like user behaviour. |
| L4-11 | Scaling for LOF | Not done | Log-transform the LOF features, then standardize. | Extreme user-years inflate the standard deviation and hide themselves. |
| L4-13 | Aggregation | Not done | Listens to one row per user-year for LOF. | One bad day disappears in a yearly summary (only "busiest day" can still catch it). |
| L4-14 | Log / power transforms | Not done | log(1+x) on the skewed LOF features. | Changes distances, so it changes which user-years LOF flags. |
| L4-17 | Sampling (dev subset) | Not done | `cohort_users.csv` has a bucket column (0–99). The genre part uses buckets 0–9 as dev users; take a dev bucket from 0–9. Check the bucket size (about 135 expected). | A small subset may contain no bots. |
| L12-1 | Anomaly types: global, contextual, collective | Not done | E.g. impossible yearly volume (global); normal volume but round-the-clock listening (contextual); a burst of listens with one timestamp or one huge import day (collective). | Collective anomalies can disappear in yearly summaries. |
| L12-2 | Challenges: noise, imbalance, interpretability, cost | Partly done | Cost: 1.46 billion listens to ~142,000 user-years. Interpretability: hand-check the top 20 flagged user-years. | Removals must be justified by hand checks. |
| L12-3 | Supervised / unsupervised / semi-supervised | Done | Unsupervised: no bot labels. | We can't measure how many bots we miss. |
| L12-4 | Univariate statistical methods (3-sigma, IQR, Grubbs' test) | Not done | IQR as a possible cross-check. Grubbs assumes normal data and finds one outlier at a time. | Misses user-years that are only odd in a combination of features. |
| L12-5 | Multivariate parametric (Mahalanobis distance, GMM) | Not done | Possible cross-check after log transform. | Assumes roughly elliptical data. |
| L12-6 | Non-parametric (histogram, KDE) | Not done | The slide method flags values in low-frequency bins (example uses a 95th-percentile cut-off). Separately, my own idea: a histogram of the LOF scores to choose the threshold. | No clear break in the histogram makes the cut-off subjective. |
| L12-7 | Proximity-based: DB(r, π)-outlier, LOF | Not done | LOF is the main method. On the slide, scores above 1 mean lower density; sklearn's `negative_outlier_factor_` has the sign flipped. Test n_neighbors 10, 20, 50. | A group of similar bots can look normal to LOF unless n_neighbors is larger than the group. |
| L12-8 | Clustering-based (distance to centroid, DBSCAN, cluster-based local outliers) | Not done | Possible cross-check. | DBSCAN depends strongly on its radius. |
| L12-9 | Classification-based (One-Class SVM); Isolation Forest (overview slide only); autoencoders (extra material) | Not done | Isolation Forest is a possible cross-check. One-Class SVM and autoencoders not planned. | Isolation Forest's contamination setting forces a fixed share to be flagged. Need a rule if it and LOF disagree. |
| L12-10 | Choosing a threshold without labels (own addition, not a slide topic) | Not done | Score distribution plus hand checks of the top-scoring user-years. | Too strict removes real heavy listeners; too loose keeps bots. |
| L12-11 | Relation to clustering | Not done | Anomalies left in the data pull k-means centroids, so cleaning comes before clustering. | LOF mostly flags heavy listeners: compare the removed and kept users afterwards. |

Not relevant for cleaning (say why in one line each): L4-5 noisy data, L4-12 discretization, L4-18 imbalanced classes.

## What I want from you
1. The checklist above, checked against the slides, with the "Planned step" column. Mark your corrections.
2. A short plan for notebooks 02 (finish: near-duplicates), 03 (LOF) and 04 (users and years). Per step:
   what and why in plain words, which checklist rows it covers, input and output, how I check it worked
   (expected number or sanity check), and 1–2 sentences for the report.
3. For LOF: a short table comparing the method families of lecture 12, and confirm or change my choice of
   LOF plus one cross-check.

## How to guide me
- Show the checklist and the plan first, and wait for my OK before any code.
- Then one notebook cell at a time: code with clear comments, the output to expect, and wait for me to paste
  the output before the next cell. When I ask, put the finished cells into an easy-to-read .ipynb file
  (a short explanation and the expected output before each cell).
- Keep answers short and in simple words; I am learning as I go and get overloaded easily. One step at a time.
- Decisions are tracked in my decision log: https://claude.ai/artifact/6oWaTMHG8sWR4Yxt9fJgnE.
  Update its decision sections when a cleaning decision is made, but never add to its change-history section.
- Do NOT create, change or delete files on my computer or in my GitHub repo, and do not run git. You may only
  read. I write and run all code myself.
