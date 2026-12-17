RQ2 (Bastian): how concentrated is a listener's listening on a few genres and artists, and how has this changed from 2005 to 2025?

Run every main notebook from this folder (RQ2 (Bastian)/): the paths are relative to it,
and every main notebook starts with `from common import *`. The EDA notebooks run from EDA/.

A listener-year is all listens of one listener in one calendar year.


1. Requirements
---------------
Python 3 with pandas, numpy, scipy, matplotlib, kneed, pyarrow (Parquet) and Jupyter;
scikit-learn only for EDA/04_PCA:

    pip install pandas numpy scipy matplotlib kneed pyarrow jupyter scikit-learn

The artist dataset has 16 M rows; Parquet reads only the columns and years asked for,
so a full run of all notebooks takes about 3 minutes.


2. Datasets
-----------
The datasets are made with ../Pre-Processing/Pre-Processing.ipynb, from the ListenBrainz
extract and MusicBrainz: section 3 (Scripts/user_genre.py) makes the genre datasets and
section 4 (Scripts/user_artist.py) the artist datasets. Listeners are split into buckets
by user id: buckets 0-9 are the main data and bucket 10 is held out as test data.

The notebooks read the .parquet files. They were converted from the .csv files that
Pre-Processing writes, with the same rows and columns (the .csv files are not kept).

The data is not in git (the artist file alone is about 290 MB). Data/ and Test_data/ only hold
a README_DATA.txt placeholder that lists the files to put there. To run the notebooks, get
RQ2_data.zip (ask Bastian) and unzip it in this folder: it holds Data/ and Test_data/ with all
.parquet and *_settings.txt files listed below. Or remake the files with Pre-Processing.

Main data (buckets 0-9), in Data/:
    user_genre_bucket_00_09_2005_2011.parquet   one row per year, user and genre:
    user_genre_bucket_00_09_2012_2016.parquet     year, user_id, genre, listens, share
    user_genre_bucket_00_09_2017_2019.parquet     (made in six year ranges to keep each run small)
    user_genre_bucket_00_09_2020_2021.parquet
    user_genre_bucket_00_09_2022_2023.parquet
    user_genre_bucket_00_09_2024_2026.parquet
    user_artist_bucket_00_09_2005_2026.parquet  one row per year, user and artist (16 M rows):
                                                  year, user_id, artist_key, artist, listens, share

    Pre-Processing settings: SPLIT = range(0, 10), genre_family = False,
    section 3 once per year range above, section 4 for all years.

Test data (bucket 10), in Test_data/:
    user_genre_bucket_10_10_2002_2026.parquet   same columns as the main genre files, plus bucket and genre_family
    user_artist_bucket_10_10_2002_2026.parquet  same columns as the main artist file
    user_year_bucket_10_10_2002_2026.parquet    total and labelled listens per user and year (not used)

    Pre-Processing settings: SPLIT = [10], YEARS = None (all years), genre_family = True,
    sections 3 and 4.

Each data file has a *_settings.txt next to it with the exact settings and row counts.

share = the item's listens / all of the listener's listens that year. For genres, listens with no
genre still count in that total, so a listener's genre shares sum to less than 1.

To remake the .parquet files after a new Pre-Processing run, convert each .csv, e.g.:
    pd.read_csv("Data/x.csv").to_parquet("Data/x.parquet", index=False)


3. Notebooks: run in this order
--------------------------------
Each notebook reads files that the earlier ones write to Output/.

00_Outliers.ipynb             (artist dataset, all years)
    Counts the number of different artists per listener-year and flags IQR outliers
    (Tukey fences per year, on log10 of the count, k = 1.5).
    Writes Output/iqr_outliers.csv. Every later main-data notebook removes these listener-years
    with drop_outliers(df). Run this first.

01_Distrubution.ipynb         (genre and artist datasets, 2005-2007)
    Fits the log-logistic curve  share covered by top n = n^k / (c^k + n^k)  to every listener's
    cumulative top-n coverage, and finds the knee of the curve (Kneedle).
    c = the n at which 50 % of listens are covered.
    Writes the knees to Output/knees.json (currently 17 genres, 28 artists).

02_Artist_Gaussian.ipynb      (artist dataset, 2005-2007)
    Distribution of the number of different artists per listener-year, with Gaussian and
    log-normal fits, and raw Tukey fences: shows why 00 uses fences on log10. Writes nothing.

04_Coverage_per_year.ipynb    (all genre datasets and the artist dataset, 2005-2025)
    Fits the log-logistic curve separately for each year and makes the table:
      genres for 50 % (c), artists for 50 % (c),
      % covered by the top genres and top artists (up to the knees from Output/knees.json), and R2.
    Writes Output/coverage_per_year.csv and the charts Output/c_genres_per_year.png,
    c_artists_per_year.png, top_genres_pct_per_year.png, top_artists_pct_per_year.png and
    listening_behaviour_index.png (all four values indexed to 2005 = 100).

05_Test.ipynb                 (test data: Test_data/)
    Repeats the steps of 00, 01, 02 and 04 on the test listeners, for genres and artists,
    with the main-data knees. Writes its own outlier table Output/test_iqr_outliers.csv
    (the main table is not touched), Output/test_coverage_per_year.csv and the charts
    Output/test_*.png. Needs Output/coverage_per_year.csv from 04.

06_Hypothesis_test.ipynb      (genre and artist datasets, 2005 and 2025)
    One-sided Mann-Whitney U test: do 2025 listeners need more artists / genres to cover
    50 % of their listens than 2005 listeners? Listeners active in both years count only
    in 2005, so the groups are independent. Bonferroni: alpha = 0.05 / 2 per test.
    Writes Output/hypothesis_test_2005_2025.csv.

EDA/
    Earlier exploration notebooks; not needed for the results above. They read ../Data/
    and write to ../Output/. EDA 01 and 02 give the first knee estimates (18 genres, 26 artists)
    on the raw mean curve; the analysis uses the fitted-model knees from 01 instead.
    EDA/01_Genre_distrubtution_per_listner.ipynb makes Figure 2 of the report.


4. Shared code
--------------
common.py holds all methods the notebooks use: loading (load_artists, load_genres,
load_artists_top_n, count_artists_all_years), counting (n_to_cover, count_items),
the log-logistic regression (make_log_logistic_regression, log_logistic_per_year,
plot_difference_curve, save_knees, load_knees, ...), outliers (iqr_outlier_table,
save_outlier_table, drop_outliers, ...) and the charts (plot_year_line, ...).


5. Running without opening Jupyter
----------------------------------
From this folder:

    python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 00_Outliers.ipynb

and the same for 01, 02, 04, 05 and 06, in that order. The EDA notebooks can be run the same way
(nbconvert runs each notebook from its own folder).
