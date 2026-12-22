
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILE_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "movie_match_year_mismatches.csv"
)

df = pd.read_csv(FILE_PATH)

print("=" * 65)
print("SCREEN SYNC - MISMATCH INVESTIGATION")
print("=" * 65)

print("\nTotal mismatches:", len(df))

# Separate missing-year records from actual year differences
missing_years = df[
    df["release_year_movielens"].isna()
    | df["release_year_tmdb"].isna()
]

different_years = df[
    df["release_year_movielens"].notna()
    & df["release_year_tmdb"].notna()
    & (
        df["release_year_movielens"]
        != df["release_year_tmdb"]
    )
]

print("\nRecords with missing release years:", len(missing_years))
print("Records with different release years:", len(different_years))

print("\n" + "=" * 65)
print("SAMPLE DIFFERENT-YEAR MATCHES")
print("=" * 65)

columns = [
    "movieId",
    "title_movielens",
    "title_tmdb",
    "release_year_movielens",
    "release_year_tmdb",
    "id"
]

if len(different_years) > 0:
    print(
        different_years[columns]
        .head(30)
        .to_string(index=False)
    )
else:
    print("No different-year matches.")

print("\n" + "=" * 65)
print("SAMPLE MISSING-YEAR MATCHES")
print("=" * 65)

if len(missing_years) > 0:
    print(
        missing_years[columns]
        .head(20)
        .to_string(index=False)
    )
else:
    print("No missing-year matches.")

print("\n" + "=" * 65)
print("INSPECTION COMPLETED")
print("=" * 65)
