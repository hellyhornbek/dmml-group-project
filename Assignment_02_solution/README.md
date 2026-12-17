# Data Mining project: how to approach this hand-in

The project studies listening behavior in the ListenBrainz data, linked to MusicBrainz metadata.
Four research questions (RQ1 to RQ4) each use their own part of one shared dataset, the **extract**.
The report is the main document; this README explains how to find and reproduce everything behind it.

You can go as deep as you like. Most readers will only need level 1.

## What is where

| Folder | Content |
|---|---|
| `Documentation (Raw Data)/` | How the raw data was downloaded, counted, filtered and turned into the extract. One numbered folder per step, each with a report (`.docx` and `.pdf`), its `Scripts/` and its `Output/`. |
| `Extract (Data)/` | Small reference input: the MusicBrainz genre relationships (`l_genre_genre`) and the genre hierarchy made from them (`genre_hierarchy.csv`). |
| `Pre-Processing/` | `Pre-Processing.ipynb` and its `Scripts/`. Turns the extract into the tables the research questions use. |
| `RQ1 (Hans)/`, `RQ2 (Bastian)/`, `RQ3 (Esraa)/`, `RQ4 (Johan)/` | One folder per research question: notebooks and a `Processed Data/` folder with the tables they read. |

## The big data (OneDrive, not in this folder)

The large files are shared in the OneDrive folder **DAMML Data**:
https://ituniversity-my.sharepoint.com/my?id=%2Fpersonal%2Fhaho%5Fitu%5Fdk%2FDocuments%2FDAMML%20Data&viewid=fcc8d4b3%2D5a82%2D4992%2D8f12%2D067a98614f58

| OneDrive folder | Content |
|---|---|
| `Extract` | The extract: 1,462,060,308 listens from 13,515 users, 2002 to 2026, as Parquet files (one folder per year, 126 GB). |
| `MusicBrainz Canonical` | MusicBrainz canonical dump (3 Nov 2026), maps artist and title to MusicBrainz ids. |
| `MusicBrainz Full` | MusicBrainz database dump, details for each id (genre, release year, artist). |

The raw ListenBrainz dump (no. 2758, 1 Nov 2026, 267 GB) is **not** included. It is only needed for level 3.

## Level 1: read the results (nothing to download)

Open the notebooks in each `RQ` folder. The tables they read are in the `Processed Data/` folder next to them,
so the notebooks run as they are. Every number in the report comes from these notebooks.

## Level 2: re-run from the extract

1. Download the three OneDrive folders and put them in one folder on your computer, for example
   `Data Mining project/` with the subfolders `Extract/`, `Raw data/MusicBrainz Full/` and `Raw data/MusicBrainz Canonical/`.
   The MusicBrainz tables are read from `Raw data/MusicBrainz Full/tables/mbdump` (the unpacked tables, see `Documentation (Raw Data)/00_Downloading`).
2. Open `Pre-Processing/Pre-Processing.ipynb`. Run the setup cell, then set the paths in section 1:
   `BASE_PATH` (the folder from step 1) and `GENRE_TAX_PATH` (the `genre_hierarchy.csv` in `Extract (Data)/`).
3. Choose what to make in the same cell: `OWNER` (decides which RQ folder the files go to), `YEARS`, `SPLIT` (user buckets 0 to 99),
   the features, and the cleaning (`DROP_DUPLICATES`, `DROP_MISSING_VALUES`).
4. Run the section for the table you need: listens (section 2, for everyone), user genre (3), user artist (4) or sessions (5).
   The files are written to the owner's `Processed Data/` folder, and the RQ notebooks read them from there.

Genre families are built from `l_genre_genre` by `Pre-Processing/Scripts/genre_taxonomy.py`; the result is `genre_hierarchy.csv`.
A small test slice (a few buckets, one year) runs in minutes. The full extract takes much longer.

## Level 3: rebuild the extract from the raw dump

Only if you want to repeat the very first steps. You need the raw dump (see `00_Downloading` for the file, the checksum and the download script),
Python 3, `zstd` and `pip install pyarrow duckdb`. Each step has a report in `Documentation (Raw Data)/` that explains what it does and what it must give.
Run from the folder that holds `Documentation (Raw Data)/`, `Extract/` and `Raw data/`:

| Step | Command | Must give |
|---|---|---|
| 1. Download | `00_Downloading/Scripts/download_listenbrainz_dump.sh` (usage in the report) | `CHECKSUM OK` |
| 2. Count | `python3 user_counts.py OUT_FOLDER <dump>.tar.zst` (in `01_ListenBrainz Overview/Scripts`) | 101,881 users, 2,990,440,915 listens |
| 3. Profile | `python3 user_year_profile.py OUT_FOLDER <dump>.tar.zst` (in `02_ListenBrainz User and Year/Scripts`) | `user_year_profile.csv` |
| 4. Cohort | `python3 "Documentation (Raw Data)/03_Cohort/Scripts/build_cohort.py" --profile "Documentation (Raw Data)/02_ListenBrainz User and Year/Output/user_year_profile.csv" --out "Extract"` | `cohort: 13,515 users, 1,462,060,308 listens` |
| 5. Extract | `caffeinate -i python3 "Documentation (Raw Data)/04_Extract/Scripts/extract.py" --dump "Raw data/ListenBrainz Full/listenbrainz-listens-dump-2758-20261101-000003-full.tar.zst" --out "Extract"` (2 to 4 hours, run the same command again if it stops) | `Extract/extract/year=YYYY/*.parquet` |
| 6. Check | `python3 "Documentation (Raw Data)/04_Extract/Scripts/extract.py" --check --out "Extract"` | `RESULT: ALL CHECKS PASSED` |

The cohort rule (agreed 11 Nov 2026): at least 5 consecutive years with 2,000 to 40,000 listens each (2026 scaled by 10/12),
and no year above 40,000 anywhere in the history. The settings are saved in `config.json`.

## Dependencies

Everything runs in the course environment (`damml2026`), which already has pandas, NumPy, matplotlib, seaborn,
scikit-learn, SciPy and kneed. On top of that you need:

| Package | Needed for | Level |
|---|---|---|
| `duckdb` | Reading the Parquet files and building the tables (Pre-Processing, RQ3 notebooks, RQ4 `src/session_gap.py`, the extract check) | 1, 2, 3 |
| `pyarrow` | Writing the extract (`extract.py`) and linking listens to MusicBrainz (`listens_slice.py`) | 2, 3 |
| `zstandard` | Reading the compressed MusicBrainz canonical dump in the MusicBrainz linking | 2 |
| `unidecode` | Normalising artist and title names before matching them to MusicBrainz | 2 |
| `zstd` (command-line tool, not a Python package) | Unpacking the raw ListenBrainz dump on the fly | 3 |

Install the Python packages in the activated environment with:

```bash
pip install duckdb pyarrow zstandard unidecode
```

Install `zstd` with `brew install zstd` (macOS) or `sudo apt install zstd` (Ubuntu/Debian).
