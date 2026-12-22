
import pandas as pd
import re
import unicodedata
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MOVIELENS_PATH = BASE_DIR / "data" / "raw" / "MovieLens" / "ml-1m" / "movies.dat"
TMDB_PATH = BASE_DIR / "data" / "raw" / "TMDB" / "tmdb_5000_movies.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

print("=" * 60)
print("LOADING DATASETS")
print("=" * 60)

movielens = pd.read_csv(
    MOVIELENS_PATH,
    sep="::",
    engine="python",
    encoding="latin-1",
    names=["movieId", "title", "genres"]
)

tmdb = pd.read_csv(TMDB_PATH)

print("MovieLens movies:", len(movielens))
print("TMDB movies:", len(tmdb))


# --------------------------------------------------
# 3. EXTRACT MOVIELENS RELEASE YEAR
# --------------------------------------------------

def extract_year(title):
    match = re.search(r"\((\d{4})\)\s*$", str(title))

    if match:
        return int(match.group(1))

    return None


movielens["release_year_movielens"] = (
    movielens["title"].apply(extract_year)
)


# --------------------------------------------------
# 4. CLEAN MOVIE TITLES
# --------------------------------------------------

def normalize_title(title):
    if pd.isna(title):
        return ""

    title = str(title).lower().strip()

    # Normalize accented characters
    title = unicodedata.normalize("NFKD", title)
    title = title.encode("ascii", "ignore").decode("ascii")

    # Remove punctuation and special characters
    title = re.sub(r"[^a-z0-9\s]", " ", title)

    # Remove extra spaces
    title = re.sub(r"\s+", " ", title).strip()

    return title


# IMPORTANT:
# Remove the year suffix from MovieLens titles first.

movielens["clean_title"] = movielens["title"].apply(
    lambda x: re.sub(r"\s*\(\d{4}\)\s*$", "", str(x))
)

movielens["normalized_title"] = (
    movielens["clean_title"].apply(normalize_title)
)

tmdb["normalized_title"] = (
    tmdb["title"].apply(normalize_title)
)


# --------------------------------------------------
# 5. EXTRACT TMDB RELEASE YEAR
# --------------------------------------------------

tmdb["release_date"] = pd.to_datetime(
    tmdb["release_date"],
    errors="coerce"
)

tmdb["release_year_tmdb"] = (
    tmdb["release_date"].dt.year
)


# --------------------------------------------------
# 6. MERGE USING NORMALIZED TITLES
# --------------------------------------------------

print("\n" + "=" * 60)
print("MATCHING MOVIE TITLES")
print("=" * 60)

candidates = pd.merge(
    movielens,
    tmdb,
    on="normalized_title",
    how="inner",
    suffixes=("_movielens", "_tmdb")
)

print("Total candidate matches:", len(candidates))


# --------------------------------------------------
# 7. VALIDATE RELEASE YEARS
# --------------------------------------------------

candidates["year_match"] = (
    candidates["release_year_movielens"].notna()
    & candidates["release_year_tmdb"].notna()
    & (
        candidates["release_year_movielens"]
        == candidates["release_year_tmdb"]
    )
)

valid_matches = candidates[
    candidates["year_match"]
].copy()

year_mismatches = candidates[
    ~candidates["year_match"]
].copy()


# --------------------------------------------------
# 8. CHECK AMBIGUOUS MATCHES
# --------------------------------------------------

multiple_tmdb_candidates = candidates[
    candidates.duplicated(
        subset=["movieId"],
        keep=False
    )
].sort_values("movieId")

multiple_movielens_candidates = candidates[
    candidates.duplicated(
        subset=["id"],
        keep=False
    )
].sort_values("id")


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("MOVIE MATCH VALIDATION")
print("=" * 60)

print("Total candidate matches:", len(candidates))
print("Exact release-year matches:", len(valid_matches))
print("Year mismatches or missing years:", len(year_mismatches))

print("\n" + "=" * 60)
print("AMBIGUOUS TITLE MATCHES")
print("=" * 60)

print(
    "MovieLens movies with multiple TMDB candidates:",
    multiple_tmdb_candidates["movieId"].nunique()
)

print(
    "TMDB movies with multiple MovieLens candidates:",
    multiple_movielens_candidates["id"].nunique()
)

print("\nSample ambiguous matches:")

if len(multiple_tmdb_candidates) > 0:
    print(
        multiple_tmdb_candidates[
            [
                "movieId",
                "title_movielens",
                "title_tmdb",
                "release_year_movielens",
                "release_year_tmdb",
                "id"
            ]
        ].head(10).to_string(index=False)
    )
else:
    print("No multiple-TMDB-candidate matches found.")


print("\n" + "=" * 60)
print("SAMPLE YEAR-VALIDATED MATCHES")
print("=" * 60)

if len(valid_matches) > 0:
    print(
        valid_matches[
            [
                "movieId",
                "id",
                "title_movielens",
                "title_tmdb",
                "release_year_movielens",
                "release_year_tmdb"
            ]
        ].head(20).to_string(index=False)
    )
else:
    print("No year-validated matches found.")


# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

candidate_path = OUTPUT_DIR / "movie_match_candidates.csv"
validated_path = OUTPUT_DIR / "year_validated_matches.csv"
mismatch_path = OUTPUT_DIR / "movie_match_year_mismatches.csv"

candidates.to_csv(candidate_path, index=False)
valid_matches.to_csv(validated_path, index=False)
year_mismatches.to_csv(mismatch_path, index=False)

print("\n" + "=" * 60)
print("FILES SAVED")
print("=" * 60)

print("Candidate matches:", candidate_path)
print("Year-validated matches:", validated_path)
print("Year mismatches:", mismatch_path)

print("\nVALIDATION COMPLETED SUCCESSFULLY!")
