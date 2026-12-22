
import joblib
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

COLLAB_MODEL_PATH = "models/collaborative_recommender.joblib"
CONTENT_MODEL_PATH = "models/content_recommender.joblib"

RATINGS_PATH = "data/raw/MovieLens/ml-1m/ratings.dat"
MOVIES_PATH = "data/raw/MovieLens/ml-1m/movies.dat"

COLLAB_WEIGHT = 0.70
CONTENT_WEIGHT = 0.30

# --------------------------------------------------
# 2. Load models and datasets
# --------------------------------------------------

print("Loading ScreenSync Hybrid Recommendation System...")

collab_model = joblib.load(COLLAB_MODEL_PATH)
content_model = joblib.load(CONTENT_MODEL_PATH)

ratings = pd.read_csv(
    RATINGS_PATH,
    sep="::",
    engine="python",
    names=["userId", "movieId", "rating", "timestamp"]
)

movies = pd.read_csv(
    MOVIES_PATH,
    sep="::",
    engine="python",
    names=["movieId", "title", "genres"],
    encoding="latin-1"
)

print("Models loaded successfully!")

# --------------------------------------------------
# 3. Extract collaborative model parameters
# --------------------------------------------------

global_mean = collab_model["global_mean"]

user_to_index = collab_model["user_to_index"]
movie_to_index = collab_model["movie_to_index"]

user_factors = collab_model["user_factors"]
movie_factors = collab_model["movie_factors"]

user_bias = collab_model["user_bias"]
movie_bias = collab_model["movie_bias"]

# --------------------------------------------------
# 4. Extract content model parameters
# --------------------------------------------------

content_movie_ids = content_model["movie_ids"]
content_movie_titles = content_model["movie_titles"]
content_similarity = content_model["similarity_matrix"]

content_id_to_index = {
    int(movie_id): index
    for index, movie_id in enumerate(content_movie_ids)
}

# --------------------------------------------------
# 5. Content-based user preference scores
# --------------------------------------------------

def get_content_scores(user_id):

    user_history = ratings[
        (ratings["userId"] == user_id)
        & (ratings["rating"] >= 4)
    ]

    scores = {}

    for _, row in user_history.iterrows():

        movie_id = int(row["movieId"])

        if movie_id not in content_id_to_index:
            continue

        movie_index = content_id_to_index[movie_id]

        similarity_scores = content_similarity[movie_index]

        for index, similarity in enumerate(similarity_scores):

            recommended_movie_id = int(content_movie_ids[index])

            if recommended_movie_id == movie_id:
                continue

            scores[recommended_movie_id] = (
                scores.get(recommended_movie_id, 0)
                + float(similarity)
            )

    return scores


# --------------------------------------------------
# 6. Collaborative filtering scores
# --------------------------------------------------

def get_collaborative_score(user_id, movie_id):

    if user_id not in user_to_index:
        return global_mean

    if movie_id not in movie_to_index:
        return global_mean + user_bias[user_to_index[user_id]]

    user_index = user_to_index[user_id]
    movie_index = movie_to_index[movie_id]

    prediction = (
        global_mean
        + user_bias[user_index]
        + movie_bias[movie_index]
        + np.dot(
            user_factors[user_index],
            movie_factors[movie_index]
        )
    )

    return float(np.clip(prediction, 1, 5))


# --------------------------------------------------
# 7. Generate hybrid recommendations
# --------------------------------------------------

def recommend_hybrid(user_id, top_n=10):

    if user_id not in user_to_index:
        print("User not found in training data.")
        return pd.DataFrame()

    print(f"\nGenerating hybrid recommendations for User {user_id}...")

    # Exclude movies already rated by the user
    rated_movies = set(
        ratings.loc[
            ratings["userId"] == user_id,
            "movieId"
        ]
    )

    # Get content-based preference scores
    content_scores = get_content_scores(user_id)

    # Normalize content scores to a 0–1 range
    if content_scores:

        max_content_score = max(content_scores.values())

        if max_content_score > 0:
            content_scores = {
                movie_id: score / max_content_score
                for movie_id, score in content_scores.items()
            }

    # Generate candidates available in both models
    candidate_movies = [
        movie_id
        for movie_id in movie_to_index
        if movie_id not in rated_movies
    ]

    results = []

    for movie_id in candidate_movies:

        collab_score = get_collaborative_score(
            user_id,
            movie_id
        )

        # Convert collaborative rating from 1–5 into 0–1
        normalized_collab = (collab_score - 1) / 4

        content_score = content_scores.get(
            movie_id,
            0
        )

        hybrid_score = (
            COLLAB_WEIGHT * normalized_collab
            + CONTENT_WEIGHT * content_score
        )

        results.append({
            "movieId": movie_id,
            "Collaborative Score": round(collab_score, 3),
            "Content Score": round(content_score, 3),
            "Hybrid Score": round(hybrid_score, 4)
        })

    # Sort by hybrid score
    results.sort(
        key=lambda item: item["Hybrid Score"],
        reverse=True
    )

    recommendations = pd.DataFrame(
        results[:top_n]
    )

    # Add movie titles and genres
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
            "Collaborative Score",
            "Content Score",
            "Hybrid Score"
        ]
    ]

    return recommendations


# --------------------------------------------------
# 8. Run the hybrid recommender
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== SCREEN SYNC ==========")
    print("HYBRID MOVIE RECOMMENDATION ENGINE")

    print("\nExample User IDs: 1, 2, 3, 4, 5")

    try:

        user_id = int(
            input("\nEnter User ID: ")
        )

        top_n = int(
            input("How many recommendations? ")
        )

        if top_n <= 0:
            print("Enter a positive number.")

        else:

            recommendations = recommend_hybrid(
                user_id,
                top_n
            )

            print("\n========== HYBRID RECOMMENDATIONS ==========")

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
