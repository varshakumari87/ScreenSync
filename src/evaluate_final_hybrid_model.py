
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

RANDOM_SEED = 42
SAMPLE_SIZE = 300

print("Loading ScreenSync final hybrid evaluation data...")

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

train = pd.read_csv(
    "data/processed/ratings_train_final.csv"
)

test = pd.read_csv(
    "data/processed/ratings_test.csv"
)

print("Training ratings:", len(train))
print("Testing ratings:", len(test))

# --------------------------------------------------
# 3. Load final collaborative model
# --------------------------------------------------

collab_model = joblib.load(
    "models/collaborative_recommender_final.joblib"
)

global_mean = collab_model["global_mean"]

user_to_index = collab_model["user_to_index"]
movie_to_index = collab_model["movie_to_index"]

user_factors = collab_model["user_factors"]
movie_factors = collab_model["movie_factors"]

user_bias = collab_model["user_bias"]
movie_bias = collab_model["movie_bias"]

# --------------------------------------------------
# 4. Load content model
# --------------------------------------------------

content_model = joblib.load(
    "models/content_recommender.joblib"
)

content_movie_ids = content_model["movie_ids"]

content_similarity = content_model[
    "similarity_matrix"
]

content_id_to_index = {
    int(movie_id): index
    for index, movie_id in enumerate(content_movie_ids)
}

# --------------------------------------------------
# 5. Prepare user histories
# --------------------------------------------------

train_by_user = {
    int(user_id): group
    for user_id, group in train.groupby("userId")
}

test_relevant_by_user = {
    int(user_id): set(
        group.loc[
            group["rating"] >= RELEVANT_RATING,
            "movieId"
        ].astype(int)
    )
    for user_id, group in test.groupby("userId")
}

# --------------------------------------------------
# 6. Select reproducible evaluation sample
# --------------------------------------------------

eligible_users = sorted(
    set(train_by_user)
    & set(test_relevant_by_user)
)

rng = np.random.default_rng(RANDOM_SEED)

sample_size = min(
    SAMPLE_SIZE,
    len(eligible_users)
)

sample_users = rng.choice(
    eligible_users,
    size=sample_size,
    replace=False
)

print("\nUsers selected:", len(sample_users))

# --------------------------------------------------
# 7. Calculate content preference scores
# --------------------------------------------------

def get_content_scores(user_id):

    history = train_by_user[user_id]

    liked_movies = history.loc[
        history["rating"] >= RELEVANT_RATING,
        "movieId"
    ]

    scores = {}

    for movie_id in liked_movies:

        movie_id = int(movie_id)

        if movie_id not in content_id_to_index:
            continue

        content_index = content_id_to_index[movie_id]

        similarities = content_similarity[content_index]

        for index, similarity in enumerate(similarities):

            recommended_id = int(
                content_movie_ids[index]
            )

            if recommended_id == movie_id:
                continue

            scores[recommended_id] = (
                scores.get(recommended_id, 0.0)
                + float(similarity)
            )

    if scores:

        maximum = max(scores.values())

        if maximum > 0:

            scores = {
                movie_id: score / maximum
                for movie_id, score in scores.items()
            }

    return scores


# --------------------------------------------------
# 8. Generate collaborative and hybrid recommendations
# --------------------------------------------------

def recommend_for_user(user_id, content_scores):

    user_index = user_to_index[user_id]

    rated_movies = set(
        train_by_user[user_id]["movieId"].astype(int)
    )

    candidate_ids = [
        int(movie_id)
        for movie_id in movie_to_index
        if int(movie_id) not in rated_movies
    ]

    candidate_indices = np.array(
        [
            movie_to_index[movie_id]
            for movie_id in candidate_ids
        ],
        dtype=int
    )

    # Collaborative predictions
    predictions = (
        global_mean
        + user_bias[user_index]
        + movie_bias[candidate_indices]
        + movie_factors[candidate_indices]
        @ user_factors[user_index]
    )

    predictions = np.clip(predictions, 1, 5)

    normalized_collab = (predictions - 1) / 4

    # Content scores
    content_values = np.array(
        [
            content_scores.get(movie_id, 0.0)
            for movie_id in candidate_ids
        ],
        dtype=float
    )

    # Hybrid scores
    hybrid_scores = (
        COLLAB_WEIGHT * normalized_collab
        + CONTENT_WEIGHT * content_values
    )

    # Get top 10 from each model
    collab_top_indices = np.argsort(
        normalized_collab
    )[-TOP_N:][::-1]

    hybrid_top_indices = np.argsort(
        hybrid_scores
    )[-TOP_N:][::-1]

    collab_recommendations = [
        candidate_ids[index]
        for index in collab_top_indices
    ]

    hybrid_recommendations = [
        candidate_ids[index]
        for index in hybrid_top_indices
    ]

    return collab_recommendations, hybrid_recommendations


# --------------------------------------------------
# 9. Evaluate both recommendation systems
# --------------------------------------------------

collab_precisions = []
collab_recalls = []
collab_hits = []

hybrid_precisions = []
hybrid_recalls = []
hybrid_hits = []

evaluated_users = 0
total_relevant = 0

print("\nEvaluating recommendations...")

for user_id in sample_users:

    user_id = int(user_id)

    relevant_movies = (
        test_relevant_by_user[user_id]
        & set(movie_to_index)
    )

    rated_movies = set(
        train_by_user[user_id]["movieId"].astype(int)
    )

    relevant_movies -= rated_movies

    if not relevant_movies:
        continue

    content_scores = get_content_scores(user_id)

    collab_recommendations, hybrid_recommendations = (
        recommend_for_user(
            user_id,
            content_scores
        )
    )

    collab_count = len(
        set(collab_recommendations) & relevant_movies
    )

    hybrid_count = len(
        set(hybrid_recommendations) & relevant_movies
    )

    # Collaborative metrics
    collab_precisions.append(
        collab_count / TOP_N
    )

    collab_recalls.append(
        collab_count / len(relevant_movies)
    )

    collab_hits.append(
        1 if collab_count > 0 else 0
    )

    # Hybrid metrics
    hybrid_precisions.append(
        hybrid_count / TOP_N
    )

    hybrid_recalls.append(
        hybrid_count / len(relevant_movies)
    )

    hybrid_hits.append(
        1 if hybrid_count > 0 else 0
    )

    evaluated_users += 1
    total_relevant += len(relevant_movies)

# --------------------------------------------------
# 10. Display final results
# --------------------------------------------------

if evaluated_users == 0:

    print("No eligible users found.")

else:

    collab_precision = np.mean(collab_precisions)
    collab_recall = np.mean(collab_recalls)
    collab_hit_rate = np.mean(collab_hits)

    hybrid_precision = np.mean(hybrid_precisions)
    hybrid_recall = np.mean(hybrid_recalls)
    hybrid_hit_rate = np.mean(hybrid_hits)

    print("\n========== FINAL SCREEN SYNC EVALUATION ==========")

    print("Users evaluated:", evaluated_users)

    print("Total relevant test movies:", total_relevant)

    print("\n--- Collaborative Filtering ---")

    print("Precision@10:", round(collab_precision, 4))
    print("Recall@10:", round(collab_recall, 4))
    print("Hit Rate@10:", round(collab_hit_rate, 4))

    print("\n--- Hybrid Recommendation System (70:30) ---")

    print("Precision@10:", round(hybrid_precision, 4))
    print("Recall@10:", round(hybrid_recall, 4))
    print("Hit Rate@10:", round(hybrid_hit_rate, 4))

    print("\n--- Hybrid Improvement ---")

    print(
        "Precision improvement:",
        round(
            (hybrid_precision - collab_precision)
            / collab_precision * 100,
            2
        ),
        "%"
    )

    print(
        "Recall improvement:",
        round(
            (hybrid_recall - collab_recall)
            / collab_recall * 100,
            2
        ),
        "%"
    )

    print(
        "Hit Rate improvement:",
        round(
            (hybrid_hit_rate - collab_hit_rate)
            / collab_hit_rate * 100,
            2
        ),
        "%"
    )

    # --------------------------------------------------
    # 11. Save evaluation summary
    # --------------------------------------------------

    summary = pd.DataFrame([
        {
            "Model": "Collaborative Filtering",
            "Precision@10": collab_precision,
            "Recall@10": collab_recall,
            "Hit Rate@10": collab_hit_rate
        },
        {
            "Model": "Hybrid (70:30)",
            "Precision@10": hybrid_precision,
            "Recall@10": hybrid_recall,
            "Hit Rate@10": hybrid_hit_rate
        }
    ])

    summary.to_csv(
        "data/processed/final_hybrid_evaluation.csv",
        index=False
    )

    print(
        "\nResults saved to "
        "data/processed/final_hybrid_evaluation.csv"
    )

    print("\nFinal evaluation completed successfully!")
