
import joblib
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. Load trained model and MovieLens movies
# --------------------------------------------------

MODEL_PATH = "models/collaborative_recommender.joblib"
MOVIES_PATH = "data/raw/MovieLens/ml-1m/movies.dat"
RATINGS_PATH = "data/raw/MovieLens/ml-1m/ratings.dat"

print("Loading collaborative recommendation system...")

model = joblib.load(MODEL_PATH)

movies = pd.read_csv(
    MOVIES_PATH,
    sep="::",
    engine="python",
    names=["movieId", "title", "genres"],
    encoding="latin-1"
)

ratings = pd.read_csv(
    RATINGS_PATH,
    sep="::",
    engine="python",
    names=["userId", "movieId", "rating", "timestamp"]
)

print("Model and movie data loaded successfully.")

# --------------------------------------------------
# 2. Extract trained parameters
# --------------------------------------------------

global_mean = model["global_mean"]

user_to_index = model["user_to_index"]
movie_to_index = model["movie_to_index"]

user_factors = model["user_factors"]
movie_factors = model["movie_factors"]

user_bias = model["user_bias"]
movie_bias = model["movie_bias"]


# --------------------------------------------------
# 3. Generate recommendations for a user
# --------------------------------------------------

def recommend_movies(user_id, top_n=10):

    if user_id not in user_to_index:
        print(f"User ID {user_id} was not found in training data.")
        return pd.DataFrame()

    print(f"\nGenerating recommendations for User {user_id}...")

    user_index = user_to_index[user_id]

    # Find movies already rated by this user
    rated_movies = set(
        ratings.loc[
            ratings["userId"] == user_id,
            "movieId"
        ]
    )

    # Candidate movies must exist in the trained model
    candidate_movies = [
        movie_id
        for movie_id in movie_to_index
        if movie_id not in rated_movies
    ]

    predictions = []

    for movie_id in candidate_movies:

        movie_index = movie_to_index[movie_id]

        predicted_rating = (
            global_mean
            + user_bias[user_index]
            + movie_bias[movie_index]
            + np.dot(
                user_factors[user_index],
                movie_factors[movie_index]
            )
        )

        # Ratings are limited to the 1–5 scale
        predicted_rating = np.clip(
            predicted_rating,
            1,
            5
        )

        predictions.append(
            (movie_id, predicted_rating)
        )

    # Sort by predicted rating
    predictions.sort(
        key=lambda item: item[1],
        reverse=True
    )

    # Select top N movies
    top_predictions = predictions[:top_n]

    recommendations = pd.DataFrame(
        top_predictions,
        columns=["movieId", "Predicted Rating"]
    )

    # Add movie information
    recommendations = recommendations.merge(
        movies,
        on="movieId",
        how="left"
    )

    recommendations = recommendations[
        [
            "movieId",
            "title",
            "genres",
            "Predicted Rating"
        ]
    ]

    return recommendations


# --------------------------------------------------
# 4. Display recommendations
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== SCREEN SYNC ==========")
    print("COLLABORATIVE MOVIE RECOMMENDER")

    print("\nExample User IDs: 1, 2, 3, 4, 5")

    try:
        user_id = int(
            input("\nEnter User ID: ")
        )

        top_n = int(
            input("How many recommendations? ")
        )

        if top_n <= 0:
            print("Please enter a positive recommendation count.")

        else:
            recommendations = recommend_movies(
                user_id,
                top_n
            )

            print("\n========== TOP MOVIE RECOMMENDATIONS ==========")

            if not recommendations.empty:
                print(
                    recommendations.to_string(
                        index=False
                    )
                )
            else:
                print("No recommendations available.")

    except ValueError:
        print("Please enter valid numeric values.")
