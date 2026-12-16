RQ2 (Bastian): how concentrated is a listener's listening on a few genres and artists, and how has this changed from 2005 to 2025?

Run every notebook from this folder (RQ2 (Bastian)/): the paths are relative to it,
and every notebook starts with `from common import *`.


1. Requirements
---------------
Python 3 with pandas, numpy, scipy, matplotlib, kneed and Jupyter:

    pip install pandas numpy scipy matplotlib kneed jupyter

Reading the artist file needs a few GB of RAM: it is read in chunks, but the result is still large.


2. Datasets
-----------
The data files are made with ../Pre-Processing/Pre-Processing.ipynb, from the ListenBrainz
extract and MusicBrainz. Listeners are split into buckets by user id:
buckets 0-9 are the main data and bucket 10 is held out as test data.

Main data (buckets 0-9), in Data/ (in .gitignore, so it is not in git):
    user_genre_bucket_00_09_2005_2011.csv   one row per year, user and genre:
    user_genre_bucket_00_09_2012_2016.csv     year, user_id, genre, listens, share
    user_genre_bucket_00_09_2017_2019.csv     (made in six year ranges to keep each run small)
    user_genre_bucket_00_09_2020_2021.csv
    user_genre_bucket_00_09_2022_2023.csv
    user_genre_bucket_00_09_2024_2026.csv
    user_artist_bucket_00_09_2005_2026.csv  one row per year, user and artist (about 1 GB):
                                              year, user_id, artist_key, artist, listens, share

    Pre-Processing settings: SPLIT = range(0, 10), genre_family = False,
    section 3 (user genre table) once per year range above, section 4 (user artist table) for all years.

Test data (bucket 10), in Test_data/:
    user_genre_bucket_10_10_2002_2026.csv   same columns as the main genre files, plus bucket and genre_family
    user_artist_bucket_10_10_2002_2026.csv  same columns as the main artist file (about 100 MB)
    user_year_bucket_10_10_2002_2026.csv    total and labelled listens per user and year (not used)

    Pre-Processing settings: SPLIT = [10], YEARS = None (all years), genre_family = True,
    sections 3 and 4.

Each data file has a *_settings.txt next to it with the exact settings and row counts.

share = the item's listens / all of the listener's listens that year. For genres, listens with no
genre still count in that total, so a listener's genre shares sum to less than 1.

Note: the test artist file is over 100 MB, which is GitHub's limit for one file, so do not commit it.


3. Notebooks: run in this order
--------------------------------
00_Outliers.ipynb             (main data: artist file)
    Counts the number of different artists per listener-year and flags IQR outliers
    (Tukey fences per year, on log10 of the count, k = 1.5).
    Writes Output/iqr_outliers.csv. Every later main-data notebook removes these listener-years
    with drop_outliers(df). Run this first.

01_Distrubution.ipynb         (main data: genre file 2005-2011, artist file; years 2005-2007)
    Fits the log-logistic curve  share covered by top n = n^k / (c^k + n^k)  to every listener's
    cumulative top-n coverage, and finds the knee of the curve (Kneedle).
    c = the n at which 50 % of listens are covered.

02_Artist_Gaussian.ipynb      (main data: artist file; years 2005-2007)
    Distribution of the number of different artists per listener, with Gaussian and log-normal fits.

03_Distrubtuion_across_years.ipynb
    Empty at the moment.

04_Coverage_per_year.ipynb    (main data: all genre files, artist file; years 2005-2025)
    Fits the log-logistic curve separately for each year and makes the table:
      genres for 50 % (c), artists for 50 % (c),
      % covered by the top 16 genres, % covered by the top 27 artists (the knees), and R2.
    Writes Output/coverage_per_year.csv and the charts Output/c_genres_per_year.png,
    c_artists_per_year.png, top_genres_pct_per_year.png, top_artists_pct_per_year.png and
    listening_behaviour_index.png (all four values indexed to 2005 = 100).
    Reads the whole artist file in chunks: takes a few minutes.

05_Test.ipynb                 (test data: Test_data/)
    Repeats the steps of 00, 01, 02 and 04 on the test listeners, for genres and artists.
    Writes its own outlier table Output/test_iqr_outliers.csv (the main table is not touched),
    Output/test_coverage_per_year.csv and the charts Output/test_*.png.
    Needs Output/coverage_per_year.csv from 04 to compare the test data with the main data,
    so run 04 first.

EDA/
    Earlier exploration notebooks. Not needed for the results above.


4. Shared code
--------------
common.py holds all methods the notebooks use: loading (load_artists, load_artists_top_n,
count_artists_all_years), outliers (iqr_outlier_table, save_outlier_table, drop_outliers, ...),
the log-logistic regression (make_log_logistic_regression, log_logistic_per_year,
plot_difference_curve, ...) and the charts (plot_year_line, ...).


5. Running without opening Jupyter
----------------------------------
From this folder:

    python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 00_Outliers.ipynb

and the same for 01, 02, 04 and 05, in that order.
