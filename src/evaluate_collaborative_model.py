
import joblib
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Load model and test data
# --------------------------------------------------

print("Loading collaborative filtering model...")

model = joblib.load(
    "models/collaborative_recommender.joblib"
)

test_data = pd.read_csv(
    "data/processed/ratings_test.csv"
)

print("Test ratings:", len(test_data))

# --------------------------------------------------
# 2. Extract trained model parameters
# --------------------------------------------------

global_mean = model["global_mean"]

user_to_index = model["user_to_index"]
movie_to_index = model["movie_to_index"]

user_factors = model["user_factors"]
movie_factors = model["movie_factors"]

user_bias = model["user_bias"]
movie_bias = model["movie_bias"]

# --------------------------------------------------
# 3. Convert test IDs into model indices
# --------------------------------------------------

user_indices = (
    test_data["userId"]
    .map(user_to_index)
    .fillna(-1)
    .to_numpy(dtype=int)
)

movie_indices = (
    test_data["movieId"]
    .map(movie_to_index)
    .fillna(-1)
    .to_numpy(dtype=int)
)

actual_ratings = test_data["rating"].to_numpy(
    dtype=np.float32
)

known_users = user_indices >= 0
known_movies = movie_indices >= 0
known_pairs = known_users & known_movies

# --------------------------------------------------
# 4. Generate predictions
# --------------------------------------------------

print("\nGenerating test predictions...")

predictions = np.full(
    len(test_data),
    global_mean,
    dtype=np.float32
)

# Add user bias where the user exists in training
predictions[known_users] += user_bias[
    user_indices[known_users]
]

# Add movie bias where the movie exists in training
predictions[known_movies] += movie_bias[
    movie_indices[known_movies]
]

# Add latent-factor interaction where both are known
predictions[known_pairs] += np.sum(
    user_factors[user_indices[known_pairs]]
    * movie_factors[movie_indices[known_pairs]],
    axis=1
)

# --------------------------------------------------
# 5. Calculate evaluation metrics
# --------------------------------------------------

errors = actual_ratings - predictions

rmse = np.sqrt(np.mean(errors ** 2))
mae = np.mean(np.abs(errors))

# Baseline: predict the training average for everyone
baseline_predictions = np.full(
    len(test_data),
    global_mean,
    dtype=np.float32
)

baseline_errors = actual_ratings - baseline_predictions

baseline_rmse = np.sqrt(
    np.mean(baseline_errors ** 2)
)

baseline_mae = np.mean(
    np.abs(baseline_errors)
)

# --------------------------------------------------
# 6. Display evaluation results
# --------------------------------------------------

print("\n========== MODEL EVALUATION ==========")

print("Test ratings:", len(test_data))

print("\nCold-start information:")
print("Known users:", int(known_users.sum()))
print("Known movies:", int(known_movies.sum()))
print("Known user-movie pairs:", int(known_pairs.sum()))
print("Unknown user-movie pairs:", int((~known_pairs).sum()))

print("\nBaseline performance:")
print("Baseline RMSE:", round(baseline_rmse, 4))
print("Baseline MAE:", round(baseline_mae, 4))

print("\nCollaborative model performance:")
print("Test RMSE:", round(rmse, 4))
print("Test MAE:", round(mae, 4))

improvement = (
    (baseline_rmse - rmse) / baseline_rmse
) * 100

print("\nRMSE improvement over baseline:",
      round(improvement, 2), "%")

# --------------------------------------------------
# 7. Save prediction results
# --------------------------------------------------

results = test_data.copy()

results["predicted_rating"] = predictions
results["absolute_error"] = np.abs(errors)

results.to_csv(
    "data/processed/collaborative_test_predictions.csv",
    index=False
)

print("\nPrediction results saved:")
print("data/processed/collaborative_test_predictions.csv")

print("\nSample predictions:")
print(results.head(10).to_string(index=False))

print("\nEvaluation completed successfully!")
