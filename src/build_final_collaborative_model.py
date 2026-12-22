
import joblib
import numpy as np
import pandas as pd
import time
import os

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

N_FACTORS = 50
EPOCHS = 20
LEARNING_RATE = 0.005
REGULARIZATION = 0.02
RANDOM_SEED = 42

print("Building ScreenSync final collaborative model...")

start_time = time.time()

# --------------------------------------------------
# 2. Load final training data
# --------------------------------------------------

ratings = pd.read_csv(
    "data/processed/ratings_train_final.csv"
)

print("Training ratings:", len(ratings))

# --------------------------------------------------
# 3. Create user and movie mappings
# --------------------------------------------------

unique_users = ratings["userId"].unique()
unique_movies = ratings["movieId"].unique()

user_to_index = {
    int(user_id): index
    for index, user_id in enumerate(unique_users)
}

movie_to_index = {
    int(movie_id): index
    for index, movie_id in enumerate(unique_movies)
}

n_users = len(user_to_index)
n_movies = len(movie_to_index)

print("Unique users:", n_users)
print("Unique movies:", n_movies)

# --------------------------------------------------
# 4. Convert ratings into indexed arrays
# --------------------------------------------------

user_indices = ratings["userId"].map(
    user_to_index
).to_numpy(dtype=np.int32)

movie_indices = ratings["movieId"].map(
    movie_to_index
).to_numpy(dtype=np.int32)

rating_values = ratings["rating"].to_numpy(
    dtype=np.float64
)

global_mean = float(np.mean(rating_values))

print("Global mean rating:", round(global_mean, 4))

# --------------------------------------------------
# 5. Initialize model parameters
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

user_factors = rng.normal(
    0,
    0.1,
    (n_users, N_FACTORS)
)

movie_factors = rng.normal(
    0,
    0.1,
    (n_movies, N_FACTORS)
)

user_bias = np.zeros(n_users)
movie_bias = np.zeros(n_movies)

# --------------------------------------------------
# 6. Train matrix factorization model
# --------------------------------------------------

print("\nStarting model training...")

for epoch in range(EPOCHS):

    order = rng.permutation(len(rating_values))

    squared_error = 0.0

    for index in order:

        user_index = user_indices[index]
        movie_index = movie_indices[index]

        actual_rating = rating_values[index]

        prediction = (
            global_mean
            + user_bias[user_index]
            + movie_bias[movie_index]
            + np.dot(
                user_factors[user_index],
                movie_factors[movie_index]
            )
        )

        error = actual_rating - prediction

        squared_error += error ** 2

        # Update biases
        user_bias[user_index] += LEARNING_RATE * (
            error - REGULARIZATION * user_bias[user_index]
        )

        movie_bias[movie_index] += LEARNING_RATE * (
            error - REGULARIZATION * movie_bias[movie_index]
        )

        # Copy old user factors before updating
        old_user_factors = user_factors[user_index].copy()

        user_factors[user_index] += LEARNING_RATE * (
            error * movie_factors[movie_index]
            - REGULARIZATION * user_factors[user_index]
        )

        movie_factors[movie_index] += LEARNING_RATE * (
            error * old_user_factors
            - REGULARIZATION * movie_factors[movie_index]
        )

    rmse = np.sqrt(
        squared_error / len(rating_values)
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Training RMSE: {rmse:.4f}"
    )

# --------------------------------------------------
# 7. Save trained model
# --------------------------------------------------

model = {
    "global_mean": global_mean,
    "user_to_index": user_to_index,
    "movie_to_index": movie_to_index,
    "user_factors": user_factors,
    "movie_factors": movie_factors,
    "user_bias": user_bias,
    "movie_bias": movie_bias,
    "n_factors": N_FACTORS,
}

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/collaborative_recommender_final.joblib"
)

# --------------------------------------------------
# 8. Training summary
# --------------------------------------------------

elapsed_time = time.time() - start_time

print("\n========== FINAL MODEL SUMMARY ==========")

print("Users:", n_users)
print("Movies:", n_movies)
print("Factors:", N_FACTORS)
print("Epochs:", EPOCHS)
print("Training RMSE:", round(rmse, 4))
print("Training time:", round(elapsed_time, 2), "seconds")

print(
    "\nModel saved successfully:"
    "\nmodels/collaborative_recommender_final.joblib"
)
