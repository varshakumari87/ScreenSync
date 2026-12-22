
import joblib
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

TOP_N = 10
RELEVANT_RATING = 4.0

WEIGHT_CONFIGURATIONS = [
    (1.0, 0.0),
    (0.9, 0.1),
    (0.7, 0.3),
    (0.5, 0.5),
    (0.3, 0.7),
]

print("Loading ScreenSync weight comparison data...")

# --------------------------------------------------
# 2. Load data and models
# --------------------------------------------------

train = pd.read_csv(
    "data/processed/ratings_train.csv"
)

test = pd.read_csv(
    "data/processed/ratings_test.csv"
)

collab_model = joblib.load(
    "models/collaborative_recommender.joblib"
)

content_model = joblib.load(
    "models/content_recommender.joblib"
)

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
# 6. Prepare evaluation users
# --------------------------------------------------

eligible_users = sorted(
    set(train_by_user)
    & set(test_relevant_by_user)
)

rng = np.random.default_rng(42)

sample_size = min(300, len(eligible_users))

sample_users = rng.choice(
    eligible_users,
    size=sample_size,
    replace=False
)

print("Users selected:", len(sample_users))

# --------------------------------------------------
# 7. Generate content preference scores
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

        index = content_id_to_index[movie_id]

        similarities = content_similarity[index]

        for content_index, similarity in enumerate(similarities):

            recommended_id = int(
                content_movie_ids[content_index]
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
# 8. Generate recommendation scores
# --------------------------------------------------

def recommend_for_user(user_id, content_scores,
                       collab_weight, content_weight):

    user_index = user_to_index[user_id]

    history = train_by_user[user_id]

    rated_movies = set(
        history["movieId"].astype(int)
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

    # Vectorized collaborative filtering predictions
    predictions = (
        global_mean
        + user_bias[user_index]
        + movie_bias[candidate_indices]
        + movie_factors[candidate_indices]
        @ user_factors[user_index]
    )

    predictions = np.clip(predictions, 1, 5)

    normalized_collab = (predictions - 1) / 4

    # Content-based scores
    content_values = np.array(
        [
            content_scores.get(movie_id, 0.0)
            for movie_id in candidate_ids
        ],
        dtype=float
    )

    # Hybrid combination
    hybrid_scores = (
        collab_weight * normalized_collab
        + content_weight * content_values
    )

    # Select top N
    top_indices = np.argsort(
        hybrid_scores
    )[-TOP_N:][::-1]

    return [
        candidate_ids[index]
        for index in top_indices
    ]


# --------------------------------------------------
# 9. Compare configurations
# --------------------------------------------------

results = []

print("\nStarting weight comparison...")

for collab_weight, content_weight in WEIGHT_CONFIGURATIONS:

    print(
        f"\nTesting CF={collab_weight:.0%}, "
        f"CB={content_weight:.0%}"
    )

    precisions = []
    recalls = []
    hit_rates = []

    for user_id in sample_users:

        user_id = int(user_id)

        relevant_movies = test_relevant_by_user[user_id]

        # Only evaluate relevant movies that are
        # available in the candidate universe.
        relevant_movies = (
            relevant_movies
            & set(movie_to_index)
        )

        rated_movies = set(
            train_by_user[user_id]["movieId"].astype(int)
        )

        relevant_movies -= rated_movies

        if not relevant_movies:
            continue

        content_scores = get_content_scores(user_id)

        recommendations = recommend_for_user(
            user_id,
            content_scores,
            collab_weight,
            content_weight
        )

        hits = len(
            set(recommendations) & relevant_movies
        )

        precision = hits / TOP_N

        recall = hits / len(relevant_movies)

        hit_rate = 1 if hits > 0 else 0

        precisions.append(precision)
        recalls.append(recall)
        hit_rates.append(hit_rate)

    evaluated_users = len(precisions)

    if evaluated_users == 0:
        continue

    results.append({
        "CF Weight": collab_weight,
        "CB Weight": content_weight,
        "Users Evaluated": evaluated_users,
        "Precision@10": np.mean(precisions),
        "Recall@10": np.mean(recalls),
        "Hit Rate@10": np.mean(hit_rates),
    })

# --------------------------------------------------
# 10. Display comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== WEIGHT COMPARISON RESULTS ==========")

if results_df.empty:

    print("No users could be evaluated.")

else:

    print(
        results_df.to_string(
            index=False,
            formatters={
                "CF Weight": "{:.0%}".format,
                "CB Weight": "{:.0%}".format,
                "Precision@10": "{:.4f}".format,
                "Recall@10": "{:.4f}".format,
                "Hit Rate@10": "{:.4f}".format,
            }
        )
    )

    # Select best configuration by Precision@10
    best_index = results_df[
        "Precision@10"
    ].idxmax()

    best = results_df.loc[best_index]

    print("\n========== BEST CONFIGURATION ==========")

    print(
        f"Collaborative weight: "
        f"{best['CF Weight']:.0%}"
    )

    print(
        f"Content weight: "
        f"{best['CB Weight']:.0%}"
    )

    print(
        f"Precision@10: "
        f"{best['Precision@10']:.4f}"
    )

    print(
        f"Recall@10: "
        f"{best['Recall@10']:.4f}"
    )

    print(
        f"Hit Rate@10: "
        f"{best['Hit Rate@10']:.4f}"
    )

    results_df.to_csv(
        "data/processed/hybrid_weight_comparison.csv",
        index=False
    )

    print(
        "\nResults saved to "
        "data/processed/hybrid_weight_comparison.csv"
    )

    print("\nWeight comparison completed!")
