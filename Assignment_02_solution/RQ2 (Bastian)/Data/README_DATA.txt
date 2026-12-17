Put the RQ2 training data (buckets 0-9) in this folder.

The data files are not in git (the artist file alone is about 290 MB).
Get them from RQ2_data.zip (ask Bastian), or remake them with ../../Pre-Processing/Pre-Processing.ipynb
(see ../README.txt, section 2).

Files the notebooks read from here:
    user_artist_bucket_00_09_2005_2026.parquet
    user_genre_bucket_00_09_2005_2011.parquet
    user_genre_bucket_00_09_2012_2016.parquet
    user_genre_bucket_00_09_2017_2019.parquet
    user_genre_bucket_00_09_2020_2021.parquet
    user_genre_bucket_00_09_2022_2023.parquet
    user_genre_bucket_00_09_2024_2026.parquet

Each file comes with a *_settings.txt (Pre-Processing settings and row counts); these are optional.
