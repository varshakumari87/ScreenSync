
import joblib
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Load validation data and final model
# --------------------------------------------------

print("Loading ScreenSync final collaborative model...")

validation = pd.read_csv(
    "data/processed/ratings_validation.csv"
)

model = joblib.load(
    "models/collaborative_recommender_final.joblib"
)

print("Validation ratings:", len(validation))

# --------------------------------------------------
# 2. Extract model parameters
# --------------------------------------------------

global_mean = model["global_mean"]

user_to_index = model["user_to_index"]
movie_to_index = model["movie_to_index"]

user_factors = model["user_factors"]
movie_factors = model["movie_factors"]

user_bias = model["user_bias"]
movie_bias = model["movie_bias"]

# --------------------------------------------------
# 3. Predict validation ratings
# --------------------------------------------------

actual_ratings = []
predicted_ratings = []
baseline_predictions = []

unknown_users = 0
unknown_movies = 0

for row in validation.itertuples():

    user_id = int(row.userId)
    movie_id = int(row.movieId)

    actual_rating = float(row.rating)

    # Default prediction for unknown users/movies
    prediction = global_mean

    if user_id in user_to_index:

        user_index = user_to_index[user_id]

        prediction += user_bias[user_index]

        if movie_id in movie_to_index:

            movie_index = movie_to_index[movie_id]

            prediction += (
                movie_bias[movie_index]
                + np.dot(
                    user_factors[user_index],
                    movie_factors[movie_index]
                )
            )

        else:
            unknown_movies += 1

    else:
        unknown_users += 1

    prediction = np.clip(prediction, 1, 5)

    actual_ratings.append(actual_rating)
    predicted_ratings.append(prediction)
    baseline_predictions.append(global_mean)

# --------------------------------------------------
# 4. Calculate evaluation metrics
# --------------------------------------------------

actual = np.array(actual_ratings)

predicted = np.array(predicted_ratings)

baseline = np.array(baseline_predictions)

rmse = np.sqrt(
    np.mean((actual - predicted) ** 2)
)

mae = np.mean(
    np.abs(actual - predicted)
)

baseline_rmse = np.sqrt(
    np.mean((actual - baseline) ** 2)
)

baseline_mae = np.mean(
    np.abs(actual - baseline)
)

rmse_improvement = (
    (baseline_rmse - rmse) / baseline_rmse
) * 100

mae_improvement = (
    (baseline_mae - mae) / baseline_mae
) * 100

# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

print("\n========== FINAL COLLABORATIVE EVALUATION ==========")

print("Validation ratings:", len(validation))

print("Unknown users:", unknown_users)

print("Unknown movies:", unknown_movies)

print("\n--- Matrix Factorization Model ---")

print("RMSE:", round(rmse, 4))

print("MAE:", round(mae, 4))

print("\n--- Global Mean Baseline ---")

print("RMSE:", round(baseline_rmse, 4))

print("MAE:", round(baseline_mae, 4))

print("\n--- Improvement over Baseline ---")

print("RMSE improvement:", round(rmse_improvement, 2), "%")

print("MAE improvement:", round(mae_improvement, 2), "%")

# --------------------------------------------------
# 6. Save predictions
# --------------------------------------------------

validation_results = validation.copy()

validation_results["predicted_rating"] = predicted

validation_results.to_csv(
    "data/processed/final_collaborative_validation_predictions.csv",
    index=False
)

print("\nPredictions saved successfully.")

print("\nFinal collaborative evaluation completed!")
