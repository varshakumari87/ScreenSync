
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
MOVIELENS_DIR = BASE_DIR / "data" / "raw" / "MovieLens" / "ml-1m"
TMDB_DIR = BASE_DIR / "data" / "raw" / "TMDB"

# ------------------------------------------------
# 1. Load MovieLens datasets
# ------------------------------------------------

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

# ------------------------------------------------
# 2. Load TMDB datasets
# ------------------------------------------------

tmdb_movies = pd.read_csv(TMDB_DIR / "tmdb_5000_movies.csv")
tmdb_credits = pd.read_csv(TMDB_DIR / "tmdb_5000_credits.csv")

# ------------------------------------------------
# 3. Display dataset information
# ------------------------------------------------

datasets = {
    "MovieLens Movies": movies,
    "MovieLens Ratings": ratings,
    "MovieLens Users": users,
    "TMDB Movies": tmdb_movies,
    "TMDB Credits": tmdb_credits
}

for name, df in datasets.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("\nDataset Shape:", df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nFirst 5 Rows:")
    print(df.head())

    print("\nMissing Values:")
    print(df.isnull().sum())
