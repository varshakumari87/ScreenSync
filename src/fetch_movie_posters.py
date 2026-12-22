
import os
import time
import requests
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "data" / "processed" / "screensync_content_dataset.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "movie_posters.csv"

# Load API credentials
load_dotenv(ROOT_DIR / ".env")

TOKEN = os.getenv("TMDB_API_READ_ACCESS_TOKEN")

if not TOKEN:
    raise ValueError("TMDB token not found. Check your .env file.")

# TMDB configuration
BASE_URL = "https://api.themoviedb.org/3/movie/"
IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

headers = {
    "accept": "application/json",
    "Authorization": f"Bearer {TOKEN}"
}

session = requests.Session()
session.headers.update(headers)


def fetch_poster(tmdb_id):
    """Retrieve one movie's poster path from TMDB."""

    url = f"{BASE_URL}{tmdb_id}"

    for attempt in range(4):
        try:
            response = session.get(url, timeout=20)

            if response.status_code == 200:
                data = response.json()
                return data.get("poster_path")

            if response.status_code == 401:
                raise RuntimeError(
                    "TMDB authentication failed. Check your API token."
                )

            if response.status_code == 404:
                return None

            if response.status_code == 429:
                wait_time = int(response.headers.get("Retry-After", 3))
                print(f"Rate limit reached. Waiting {wait_time} seconds...")
                time.sleep(wait_time)
                continue

            if response.status_code >= 500:
                time.sleep(2 ** attempt)
                continue

            print(
                f"TMDB error for ID {tmdb_id}: "
                f"{response.status_code}"
            )
            return None

        except requests.RequestException as error:
            if attempt == 3:
                print(f"Request failed for {tmdb_id}: {error}")
                return None

            time.sleep(2 ** attempt)

    return None


def main():
    print("Loading ScreenSync content dataset...")

    movies = pd.read_csv(DATASET_PATH)

    required_columns = {"movieId", "id", "tmdb_title"}

    if not required_columns.issubset(movies.columns):
        raise ValueError(
            f"Missing required columns: "
            f"{required_columns - set(movies.columns)}"
        )

    # Resume from previously saved results if available
    if OUTPUT_PATH.exists():
        existing = pd.read_csv(OUTPUT_PATH)
        poster_lookup = {
            int(row["tmdb_id"]): row["poster_path"]
            for _, row in existing.iterrows()
            if pd.notna(row["tmdb_id"])
        }
        print(f"Loaded {len(poster_lookup)} previously fetched results.")
    else:
        poster_lookup = {}

    # Unique TMDB IDs
    unique_ids = (
        pd.to_numeric(movies["id"], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
    )

    print("Unique TMDB movies:", len(unique_ids))

    missing_ids = [
        tmdb_id for tmdb_id in unique_ids
        if tmdb_id not in poster_lookup
    ]

    print("Posters still to fetch:", len(missing_ids))

    for index, tmdb_id in enumerate(missing_ids, start=1):

        poster_path = fetch_poster(tmdb_id)
        poster_lookup[tmdb_id] = poster_path

        if index % 25 == 0 or index == len(missing_ids):
            print(
                f"Progress: {index}/{len(missing_ids)} "
                f"| Posters found: "
                f"{sum(bool(v) for v in poster_lookup.values())}"
            )

            # Save progress so the script can resume if interrupted
            temporary = pd.DataFrame([
                {"tmdb_id": key, "poster_path": value}
                for key, value in poster_lookup.items()
            ])

            temporary.to_csv(OUTPUT_PATH, index=False)

        time.sleep(0.15)

    # Connect poster data to ScreenSync MovieLens IDs
    movies["tmdb_id"] = pd.to_numeric(
        movies["id"], errors="coerce"
    )

    movies["poster_path"] = movies["tmdb_id"].map(poster_lookup)

    movies["poster_url"] = movies["poster_path"].apply(
        lambda path: (
            f"{IMAGE_BASE_URL}{path}"
            if pd.notna(path) and path
            else None
        )
    )

    result = movies[
        ["movieId", "tmdb_id", "tmdb_title",
         "poster_path", "poster_url"]
    ].copy()

    result.to_csv(OUTPUT_PATH, index=False)

    print("\n========== POSTER FETCH SUMMARY ==========")
    print("Total mapped movies:", len(result))
    print("Posters found:", result["poster_url"].notna().sum())
    print("Posters missing:", result["poster_url"].isna().sum())
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
