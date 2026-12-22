
from pathlib import Path

import joblib
import pandas as pd


# ============================================
# 1. LOAD TRAINED MODEL
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "content_recommender.joblib"
)


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Content model not found. "
            "Run build_content_model.py first."
        )

    return joblib.load(MODEL_PATH)


model = load_model()

movie_ids = model["movie_ids"]
movie_titles = model["movie_titles"]
similarity_matrix = model["similarity_matrix"]


# ============================================
# 2. FIND MOVIE INDEX
# ============================================

def find_movie_index(movie_title):
    """
    Find a movie using case-insensitive title matching.
    """

    search_title = movie_title.strip().lower()

    if not search_title:
        return None

    for index, title in enumerate(movie_titles):

        if str(title).strip().lower() == search_title:
            return index

    # Try partial title matching.
    matches = [
        index
        for index, title in enumerate(movie_titles)
        if search_title in str(title).lower()
    ]

    if matches:
        return matches[0]

    return None


# ============================================
# 3. RECOMMEND SIMILAR MOVIES
# ============================================

def recommend_movies(movie_title, top_n=10):
    """
    Recommend movies based on content similarity.
    """

    movie_index = find_movie_index(movie_title)

    if movie_index is None:

        print(
            f"\nMovie '{movie_title}' was not found "
            "in the dataset."
        )

        return pd.DataFrame()

    # Get similarity scores for selected movie.
    similarity_scores = similarity_matrix[movie_index]

    # Sort from highest to lowest similarity.
    similar_indices = similarity_scores.argsort()[::-1]

    recommendations = []

    for index in similar_indices:

        # Exclude the movie selected by the user.
        if index == movie_index:
            continue

        recommendations.append({

            "Movie ID": movie_ids[index],

            "Movie Title": movie_titles[index],

            "Similarity Score": round(
                float(similarity_scores[index]),
                4
            )

        })

        if len(recommendations) == top_n:
            break

    return pd.DataFrame(recommendations)


# ============================================
# 4. DISPLAY RECOMMENDATIONS
# ============================================

def main():

    print("=" * 55)

    print("SCREENSYNC - CONTENT-BASED MOVIE RECOMMENDER")

    print("=" * 55)

    print("\nExample movies:")

    for title in movie_titles[:10]:
        print("-", title)

    movie_title = input(
        "\nEnter a movie title: "
    )

    recommendations = recommend_movies(
        movie_title,
        top_n=10
    )

    if not recommendations.empty:

        print("\nRecommended Movies:")

        print("=" * 75)

        print(
            recommendations.to_string(
                index=False
            )
        )

        print("=" * 75)


if __name__ == "__main__":
    main()
