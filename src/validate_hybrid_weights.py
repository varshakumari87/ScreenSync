
import joblib
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

TOP_N = 10
RELEVANT_RATING = 4.0
RANDOM_SEED = 42

WEIGHT_CONFIGURATIONS = [
    (1.0, 0.0),
    (0.9, 0.1),
    (0.7, 0.3),
    (0.5, 0.5),
    (0.3, 0.7),
]

print("Loading ScreenSync hybrid validation data...")

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

train = pd.read_csv(
    "data/processed/ratings_train_final.csv"
)

validation = pd.read_csv(
    "data/processed/ratings_validation.csv"
)

print("Training ratings:", len(train))
print("Validation ratings:", len(validation))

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

validation_relevant_by_user = {
    int(user_id): set(
        group.loc[
            group["rating"] >= RELEVANT_RATING,
            "movieId"
        ].astype(int)
    )
    for user_id, group in validation.groupby("userId")
}

# --------------------------------------------------
# 6. Select reproducible evaluation users
# --------------------------------------------------

eligible_users = sorted(
    set(train_by_user)
    & set(validation_relevant_by_user)
)

rng = np.random.default_rng(RANDOM_SEED)

sample_size = min(300, len(eligible_users))

sample_users = rng.choice(
    eligible_users,
    size=sample_size,
    replace=False
)

print("\nUsers selected:", len(sample_users))

# --------------------------------------------------
# 7. Calculate content-based preference scores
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

            recommended_id = int(content_movie_ids[index])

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
# 8. Generate recommendations
# --------------------------------------------------

def recommend_for_user(
    user_id,
    content_scores,
    collab_weight,
    content_weight
):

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

    # Collaborative filtering predictions
    predictions = (
        global_mean
        + user_bias[user_index]
        + movie_bias[candidate_indices]
        + movie_factors[candidate_indices]
        @ user_factors[user_index]
    )

    predictions = np.clip(predictions, 1, 5)

    normalized_collab = (predictions - 1) / 4

    # Content-based predictions
    content_values = np.array(
        [
            content_scores.get(movie_id, 0.0)
            for movie_id in candidate_ids
        ],
        dtype=float
    )

    # Hybrid score
    hybrid_scores = (
        collab_weight * normalized_collab
        + content_weight * content_values
    )

    top_indices = np.argsort(
        hybrid_scores
    )[-TOP_N:][::-1]

    return [
        candidate_ids[index]
        for index in top_indices
    ]


# --------------------------------------------------
# 9. Evaluate five configurations
# --------------------------------------------------

results = []

print("\nStarting validation experiments...")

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

        relevant_movies = (
            validation_relevant_by_user[user_id]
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

    if not precisions:
        continue

    results.append({
        "CF Weight": collab_weight,
        "CB Weight": content_weight,
        "Users Evaluated": len(precisions),
        "Precision@10": np.mean(precisions),
        "Recall@10": np.mean(recalls),
        "Hit Rate@10": np.mean(hit_rates),
    })

# --------------------------------------------------
# 10. Display results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== HYBRID VALIDATION RESULTS ==========")

if results_df.empty:

    print("No users available for evaluation.")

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

    best_index = results_df[
        "Precision@10"
    ].idxmax()

    best = results_df.loc[best_index]

    print("\n========== BEST VALIDATION CONFIGURATION ==========")

    print(f"Collaborative weight: {best['CF Weight']:.0%}")
    print(f"Content weight: {best['CB Weight']:.0%}")

    print(f"Precision@10: {best['Precision@10']:.4f}")
    print(f"Recall@10: {best['Recall@10']:.4f}")
    print(f"Hit Rate@10: {best['Hit Rate@10']:.4f}")

    results_df.to_csv(
        "data/processed/hybrid_validation_comparison.csv",
        index=False
    )

    print(
        "\nResults saved to "
        "data/processed/hybrid_validation_comparison.csv"
    )

    print("\nHybrid validation completed successfully!")
