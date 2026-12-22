
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

candidates = pd.read_csv(
    DATA_DIR / "movie_match_candidates.csv"
)

validated = pd.read_csv(
    DATA_DIR / "year_validated_matches.csv"
)


def inspect_duplicates(df, dataset_name):
    print("\n" + "=" * 65)
    print(dataset_name)
    print("=" * 65)

    # Multiple TMDB IDs for one MovieLens movie
    duplicate_movielens = df[
        df.duplicated(subset=["movieId"], keep=False)
    ].sort_values("movieId")

    # Multiple MovieLens IDs for one TMDB movie
    duplicate_tmdb = df[
        df.duplicated(subset=["id"], keep=False)
    ].sort_values("id")

    print(
        "\nMovieLens IDs having multiple TMDB matches:",
        duplicate_movielens["movieId"].nunique()
    )

    print(
        "TMDB IDs having multiple MovieLens matches:",
        duplicate_tmdb["id"].nunique()
    )

    columns = [
        "movieId",
        "id",
        "title_movielens",
        "title_tmdb",
        "release_year_movielens",
        "release_year_tmdb"
    ]

    print("\nMultiple TMDB candidates:")
    if len(duplicate_movielens) > 0:
        print(
            duplicate_movielens[columns]
            .to_string(index=False)
        )
    else:
        print("None")

    print("\nMultiple MovieLens candidates:")
    if len(duplicate_tmdb) > 0:
        print(
            duplicate_tmdb[columns]
            .to_string(index=False)
        )
    else:
        print("None")

    print("\nDuplicate movieId-TMDB ID pairs:")
    print(
        df.duplicated(
            subset=["movieId", "id"]
        ).sum()
    )


print("SCREEN SYNC - MAPPING AMBIGUITY CHECK")

inspect_duplicates(candidates, "ALL TITLE CANDIDATES")

inspect_duplicates(validated, "YEAR-VALIDATED CANDIDATES")

print("\n" + "=" * 65)
print("AMBIGUITY CHECK COMPLETED")
print("=" * 65)
