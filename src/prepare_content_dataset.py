
import pandas as pd
from pathlib import Path

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MAPPING_PATH = (
    PROCESSED_DIR / "year_validated_matches.csv"
)

TMDB_MOVIES_PATH = (
    RAW_DIR / "TMDB" / "tmdb_5000_movies.csv"
)

TMDB_CREDITS_PATH = (
    RAW_DIR / "TMDB" / "tmdb_5000_credits.csv"
)

OUTPUT_PATH = (
    PROCESSED_DIR / "screensync_content_dataset.csv"
)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASETS
# ============================================================

print("=" * 60)
print("SCREEN SYNC - CONTENT DATASET PREPARATION")
print("=" * 60)

print("\nLoading datasets...")

mapping = pd.read_csv(MAPPING_PATH)
tmdb_movies = pd.read_csv(TMDB_MOVIES_PATH)
tmdb_credits = pd.read_csv(TMDB_CREDITS_PATH)

print("\nDataset sizes:")
print("Validated mappings:", len(mapping))
print("TMDB movies:", len(tmdb_movies))
print("TMDB credits:", len(tmdb_credits))


# ============================================================
# 3. SELECT AND RENAME MAPPING COLUMNS
# ============================================================

print("\nPreparing validated movie mappings...")

mapping = mapping[
    [
        "movieId",
        "id",
        "title_movielens",
        "release_year_movielens",
        "genres_movielens"
    ]
].copy()

mapping = mapping.rename(
    columns={
        "title_movielens": "movielens_title",
        "genres_movielens": "movielens_genres"
    }
)

print("Mapping columns prepared successfully.")


# ============================================================
# 4. MERGE TMDB MOVIES AND CREDITS
# ============================================================

print("\nMerging TMDB movies and credits...")

tmdb_full = pd.merge(
    tmdb_movies,
    tmdb_credits,
    left_on="id",
    right_on="movie_id",
    how="left",
    validate="one_to_one",
    suffixes=("", "_credits")
)

print("Combined TMDB dataset shape:", tmdb_full.shape)


# ============================================================
# 5. MERGE VALIDATED MAPPING WITH TMDB DATA
# ============================================================

print("\nCombining MovieLens mappings with TMDB metadata...")

content_dataset = pd.merge(
    mapping,
    tmdb_full,
    on="id",
    how="left",
    validate="one_to_one",
    suffixes=("", "_tmdb")
)

print("Merged content dataset shape:", content_dataset.shape)


# ============================================================
# 6. CLEAN COLUMN NAMES
# ============================================================

print("\nCleaning column names...")

# The TMDB movie title is the main title used in our app.
# Rename it explicitly for clarity.

content_dataset = content_dataset.rename(
    columns={
        "title": "tmdb_title"
    }
)

print("Column names cleaned successfully.")


# ============================================================
# 7. CLEAN MISSING VALUES
# ============================================================

print("\nHandling missing values...")

# Text fields
text_columns = [
    "tmdb_title",
    "overview",
    "tagline",
    "genres",
    "keywords",
    "cast",
    "crew"
]

for column in text_columns:
    if column in content_dataset.columns:
        content_dataset[column] = (
            content_dataset[column].fillna("")
        )

# Numeric fields
numeric_columns = [
    "budget",
    "revenue",
    "popularity",
    "vote_average",
    "vote_count"
]

for column in numeric_columns:
    if column in content_dataset.columns:
        content_dataset[column] = (
            content_dataset[column].fillna(0)
        )

# Convert release date to datetime
content_dataset["release_date"] = pd.to_datetime(
    content_dataset["release_date"],
    errors="coerce"
)

print("Missing-value handling completed.")


# ============================================================
# 8. REMOVE DUPLICATE MOVIES
# ============================================================

print("\nChecking duplicate records...")

initial_count = len(content_dataset)

content_dataset = content_dataset.drop_duplicates(
    subset=["movieId"]
)

removed_count = initial_count - len(content_dataset)

print("Duplicate records removed:", removed_count)


# ============================================================
# 9. VERIFY DATASET INTEGRITY
# ============================================================

print("\n" + "=" * 60)
print("DATASET INTEGRITY CHECK")
print("=" * 60)

print("Total records:", len(content_dataset))

print(
    "Unique MovieLens IDs:",
    content_dataset["movieId"].nunique()
)

print(
    "Unique TMDB IDs:",
    content_dataset["id"].nunique()
)

print(
    "Duplicate MovieLens IDs:",
    content_dataset["movieId"].duplicated().sum()
)

print(
    "Duplicate TMDB IDs:",
    content_dataset["id"].duplicated().sum()
)


# ============================================================
# 10. DISPLAY IMPORTANT COLUMNS
# ============================================================

print("\n" + "=" * 60)
print("SAMPLE CONTENT DATASET")
print("=" * 60)

selected_columns = [
    "movieId",
    "id",
    "movielens_title",
    "tmdb_title",
    "genres",
    "overview",
    "cast",
    "crew"
]

print(
    content_dataset[selected_columns]
    .head(5)
    .to_string(index=False)
)


# ============================================================
# 11. CHECK MISSING VALUES
# ============================================================

print("\n" + "=" * 60)
print("MISSING VALUES CHECK")
print("=" * 60)

important_columns = [
    "movieId",
    "id",
    "tmdb_title",
    "genres",
    "keywords",
    "overview",
    "cast",
    "crew"
]

print(
    content_dataset[important_columns]
    .isnull()
    .sum()
)


# ============================================================
# 12. SAVE FINAL CONTENT DATASET
# ============================================================

print("\nSaving processed content dataset...")

content_dataset.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 60)
print("CONTENT DATASET PREPARATION COMPLETED")
print("=" * 60)

print("Output file:", OUTPUT_PATH)
print("Total movies saved:", len(content_dataset))

print("\nScreenSync content dataset is ready!")
