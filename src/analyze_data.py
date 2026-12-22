
import pandas as pd
import re
from pathlib import Path

# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MOVIELENS_DIR = BASE_DIR / "data" / "raw" / "MovieLens" / "ml-1m"
TMDB_DIR = BASE_DIR / "data" / "raw" / "TMDB"


# ==================================================
# 2. LOAD DATASETS
# ==================================================

print("\nLoading datasets...")

movies = pd.read_csv(
    MOVIELENS_DIR / "movies.dat",
    sep="::",
    engine="python",
    encoding="latin-1",
    names=["movieId", "title", "genres"]
)

ratings = pd.read_csv(
    MOVIELENS_DIR / "ratings.dat",
    sep="::",
    engine="python",
    encoding="latin-1",
    names=["userId", "movieId", "rating", "timestamp"]
)

users = pd.read_csv(
    MOVIELENS_DIR / "users.dat",
    sep="::",
    engine="python",
    encoding="latin-1",
    names=["userId", "gender", "age", "occupation", "zipCode"]
)

tmdb_movies = pd.read_csv(
    TMDB_DIR / "tmdb_5000_movies.csv"
)

tmdb_credits = pd.read_csv(
    TMDB_DIR / "tmdb_5000_credits.csv"
)

print("All datasets loaded successfully!")


# ==================================================
# 3. DATASET OVERVIEW
# ==================================================

print("\n" + "=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

datasets = {
    "MovieLens Movies": movies,
    "MovieLens Ratings": ratings,
    "MovieLens Users": users,
    "TMDB Movies": tmdb_movies,
    "TMDB Credits": tmdb_credits
}

for name, df in datasets.items():

    print("\n" + "-" * 50)
    print(name)
    print("-" * 50)

    print("Dataset Shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 Records:")
    print(df.head().to_string(index=False))

    print("\nMissing Values:")
    print(df.isnull().sum().to_string())


# ==================================================
# 4. DUPLICATE ANALYSIS
# ==================================================

print("\n" + "=" * 60)
print("DUPLICATE ANALYSIS")
print("=" * 60)

print(
    "MovieLens duplicate movie IDs:",
    movies["movieId"].duplicated().sum()
)

print(
    "MovieLens duplicate ratings:",
    ratings.duplicated().sum()
)

print(
    "TMDB duplicate movie IDs:",
    tmdb_movies["id"].duplicated().sum()
)

print(
    "TMDB duplicate credit IDs:",
    tmdb_credits["movie_id"].duplicated().sum()
)


# ==================================================
# 5. RATING DISTRIBUTION
# ==================================================

print("\n" + "=" * 60)
print("RATING DISTRIBUTION")
print("=" * 60)

rating_distribution = ratings["rating"].value_counts().sort_index()

print(rating_distribution)

print("\nAverage Rating:", ratings["rating"].mean())

print("Total Ratings:", len(ratings))


# ==================================================
# 6. TOP 10 MOST RATED MOVIES
# ==================================================

print("\n" + "=" * 60)
print("TOP 10 MOST RATED MOVIES")
print("=" * 60)

movie_stats = ratings.groupby("movieId").agg(
    rating_count=("rating", "count"),
    average_rating=("rating", "mean")
).reset_index()

movie_stats = movie_stats.merge(
    movies,
    on="movieId",
    how="left"
)

top_movies = movie_stats.sort_values(
    by="rating_count",
    ascending=False
).head(10)

print(
    top_movies[
        ["title", "rating_count", "average_rating"]
    ].to_string(index=False)
)


# ==================================================
# 7. MERGE TMDB MOVIES AND CREDITS
# ==================================================

print("\n" + "=" * 60)
print("TMDB MOVIES AND CREDITS MERGE")
print("=" * 60)

tmdb = tmdb_movies.merge(
    tmdb_credits,
    left_on="id",
    right_on="movie_id",
    how="inner",
    suffixes=("_movie", "_credit")
)

print("TMDB Movies Shape:", tmdb_movies.shape)

print("TMDB Credits Shape:", tmdb_credits.shape)

print("Merged TMDB Shape:", tmdb.shape)

print("\nMerged Columns:")
print(tmdb.columns.tolist())


# ==================================================
# 8. NORMALIZE MOVIE TITLES
# ==================================================

def normalize_title(title):

    """
    Convert movie titles into a standard format.

    Example:
    American Beauty (1999) -> american beauty
    American Beauty       -> american beauty
    """

    title = str(title).lower().strip()

    # Remove year at the end of the title
    title = re.sub(r"\s*\(\d{4}\)\s*$", "", title)

    # Remove punctuation
    title = re.sub(r"[^a-z0-9\s]", "", title)

    # Remove extra spaces
    title = " ".join(title.split())

    return title


movies["normalized_title"] = (
    movies["title"].apply(normalize_title)
)

tmdb_movies["normalized_title"] = (
    tmdb_movies["title"].apply(normalize_title)
)


# ==================================================
# 9. COMPARE MOVIE TITLES
# ==================================================

print("\n" + "=" * 60)
print("NORMALIZED TITLE OVERLAP")
print("=" * 60)

movie_titles = set(movies["normalized_title"])

tmdb_titles = set(tmdb_movies["normalized_title"])

common_titles = movie_titles.intersection(tmdb_titles)

print("MovieLens Unique Titles:", len(movie_titles))

print("TMDB Unique Titles:", len(tmdb_titles))

print("Common Normalized Titles:", len(common_titles))


# ==================================================
# 10. DISPLAY MATCHING MOVIES
# ==================================================

print("\n" + "=" * 60)
print("SAMPLE MATCHING MOVIES")
print("=" * 60)

matched_movies = movies[
    movies["normalized_title"].isin(common_titles)
].merge(
    tmdb_movies[
        ["id", "title", "normalized_title"]
    ],
    on="normalized_title",
    how="inner",
    suffixes=("_movielens", "_tmdb")
)

if not matched_movies.empty:

    print(
        matched_movies[
            ["title_movielens", "title_tmdb", "id"]
        ].head(20).to_string(index=False)
    )

else:

    print("No matching movies found.")

print("\nTotal Matching Rows:", len(matched_movies))


# ==================================================
# 11. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("SCREEN SYNC DATA ANALYSIS SUMMARY")
print("=" * 60)

print("MovieLens Movies:", len(movies))

print("MovieLens Ratings:", len(ratings))

print("MovieLens Users:", len(users))

print("TMDB Movies:", len(tmdb_movies))

print("TMDB Credits:", len(tmdb_credits))

print("Merged TMDB Movies:", len(tmdb))

print("Common Movie Titles:", len(common_titles))

print("\nData analysis completed successfully!")
