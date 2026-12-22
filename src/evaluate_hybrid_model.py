
import joblib
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

TOP_N = 10
RELEVANT_RATING = 4.0

COLLAB_WEIGHT = 0.70
CONTENT_WEIGHT = 0.30

print("Loading ScreenSync hybrid evaluation data...")

# --------------------------------------------------
# 2. Load datasets and models
# --------------------------------------------------

train = pd.read_csv(
    "data/processed/ratings_train.csv"
)

test = pd.read_csv(
    "data/processed/ratings_test.csv"
)

movies = pd.read_csv(
    "data/raw/MovieLens/ml-1m/movies.dat",
    sep="::",
    engine="python",
    names=["movieId", "title", "genres"],
    encoding="latin-1"
)

collab_model = joblib.load(
    "models/collaborative_recommender.joblib"
)

content_model = joblib.load(
    "models/content_recommender.joblib"
)

print("Training ratings:", len(train))
print("Testing ratings:", len(test))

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
content_similarity = content_model["similarity_matrix"]

content_id_to_index = {
    int(movie_id): index
    for index, movie_id in enumerate(content_movie_ids)
}

# --------------------------------------------------
# 5. Generate content preference scores
# --------------------------------------------------

def get_content_scores(user_id):

    user_history = train[
        (train["userId"] == user_id)
        & (train["rating"] >= RELEVANT_RATING)
    ]

    scores = {}

    for row in user_history.itertuples():

        movie_id = int(row.movieId)

        if movie_id not in content_id_to_index:
            continue

        movie_index = content_id_to_index[movie_id]

        similarity_scores = content_similarity[movie_index]

        for index, similarity in enumerate(similarity_scores):

            recommended_movie_id = int(
                content_movie_ids[index]
            )

            if recommended_movie_id == movie_id:
                continue

            scores[recommended_movie_id] = (
                scores.get(recommended_movie_id, 0)
                + float(similarity)
            )

    if scores:

        max_score = max(scores.values())

        if max_score > 0:

            scores = {
                movie_id: score / max_score
                for movie_id, score in scores.items()
            }

    return scores


# --------------------------------------------------
# 6. Generate collaborative score
# --------------------------------------------------

def get_collaborative_score(user_id, movie_id):

    if user_id not in user_to_index:
        return global_mean

    user_index = user_to_index[user_id]

    if movie_id not in movie_to_index:
        return global_mean + user_bias[user_index]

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
# 7. Generate hybrid top-N recommendations
# --------------------------------------------------

def recommend_for_evaluation(user_id, top_n=10):

    rated_movies = set(
        train.loc[
            train["userId"] == user_id,
            "movieId"
        ]
    )

    content_scores = get_content_scores(user_id)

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

        normalized_collab = (
            collab_score - 1
        ) / 4

        content_score = content_scores.get(
            movie_id,
            0
        )

        hybrid_score = (
            COLLAB_WEIGHT * normalized_collab
            + CONTENT_WEIGHT * content_score
        )

        results.append(
            (movie_id, hybrid_score)
        )

    results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return [
        movie_id
        for movie_id, score in results[:top_n]
    ]


# --------------------------------------------------
# 8. Evaluate Precision, Recall and Hit Rate
# --------------------------------------------------

print("\nEvaluating hybrid recommendations...")

# Select a reproducible sample of users to keep
# evaluation runtime manageable.
eligible_users = sorted(
    set(train["userId"])
    & set(test["userId"])
)

rng = np.random.default_rng(42)

sample_size = min(300, len(eligible_users))

sample_users = rng.choice(
    eligible_users,
    size=sample_size,
    replace=False
)

precisions = []
recalls = []
hit_rates = []

evaluated_users = 0

for user_id in sample_users:

    relevant_movies = set(
        test.loc[
            (test["userId"] == user_id)
            & (test["rating"] >= RELEVANT_RATING),
            "movieId"
        ]
    )

    # Recall needs at least one relevant held-out movie
    if not relevant_movies:
        continue

    recommendations = recommend_for_evaluation(
        user_id,
        TOP_N
    )

    if not recommendations:
        continue

    hits = len(
        set(recommendations) & relevant_movies
    )

    precision = hits / TOP_N
    recall = hits / len(relevant_movies)
    hit_rate = 1 if hits > 0 else 0

    precisions.append(precision)
    recalls.append(recall)
    hit_rates.append(hit_rate)

    evaluated_users += 1

# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

if evaluated_users == 0:

    print("No eligible users found for evaluation.")

else:

    print("\n========== HYBRID MODEL EVALUATION ==========")

    print("Users evaluated:", evaluated_users)

    print("Precision@10:",
          round(np.mean(precisions), 4))

    print("Recall@10:",
          round(np.mean(recalls), 4))

    print("Hit Rate@10:",
          round(np.mean(hit_rates), 4))

    print("\nEvaluation completed successfully!")
