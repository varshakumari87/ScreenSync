
import os
import time
import joblib
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

TRAIN_PATH = "data/processed/ratings_train.csv"
TEST_PATH = "data/processed/ratings_test.csv"
MODEL_DIR = "models"

N_FACTORS = 50
EPOCHS = 20
LEARNING_RATE = 0.005
REGULARIZATION = 0.02
RANDOM_STATE = 42

os.makedirs(MODEL_DIR, exist_ok=True)

# --------------------------------------------------
# 2. Load training and testing data
# --------------------------------------------------

print("Loading rating datasets...")

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

print("Training ratings:", len(train_data))
print("Testing ratings:", len(test_data))

# --------------------------------------------------
# 3. Create user and movie mappings
# --------------------------------------------------

print("\nCreating user and movie mappings...")

unique_users = train_data["userId"].unique()
unique_movies = train_data["movieId"].unique()

user_to_index = {
    user_id: index
    for index, user_id in enumerate(unique_users)
}

movie_to_index = {
    movie_id: index
    for index, movie_id in enumerate(unique_movies)
}

n_users = len(user_to_index)
n_movies = len(movie_to_index)

print("Users:", n_users)
print("Movies:", n_movies)

# Convert IDs into matrix indices
train_users = train_data["userId"].map(user_to_index).to_numpy()
train_movies = train_data["movieId"].map(movie_to_index).to_numpy()
train_ratings = train_data["rating"].to_numpy(dtype=np.float32)

# --------------------------------------------------
# 4. Initialize model parameters
# --------------------------------------------------

print("\nInitializing matrix factorization model...")

rng = np.random.default_rng(RANDOM_STATE)

global_mean = float(train_ratings.mean())

user_factors = rng.normal(
    0, 0.1, (n_users, N_FACTORS)
).astype(np.float32)

movie_factors = rng.normal(
    0, 0.1, (n_movies, N_FACTORS)
).astype(np.float32)

user_bias = np.zeros(n_users, dtype=np.float32)
movie_bias = np.zeros(n_movies, dtype=np.float32)

print("Global average rating:", round(global_mean, 4))
print("Latent factors:", N_FACTORS)

# --------------------------------------------------
# 5. Train using Stochastic Gradient Descent
# --------------------------------------------------

print("\nTraining collaborative filtering model...")

start_time = time.time()

for epoch in range(EPOCHS):

    shuffled_indices = rng.permutation(len(train_ratings))

    total_squared_error = 0.0

    for index in shuffled_indices:

        user = train_users[index]
        movie = train_movies[index]
        actual_rating = train_ratings[index]

        prediction = (
            global_mean
            + user_bias[user]
            + movie_bias[movie]
            + np.dot(user_factors[user], movie_factors[movie])
        )

        error = actual_rating - prediction

        total_squared_error += error ** 2

        # Save old user factors before updating
        old_user_factors = user_factors[user].copy()

        # Update biases
        user_bias[user] += LEARNING_RATE * (
            error - REGULARIZATION * user_bias[user]
        )

        movie_bias[movie] += LEARNING_RATE * (
            error - REGULARIZATION * movie_bias[movie]
        )

        # Update latent factors
        user_factors[user] += LEARNING_RATE * (
            error * movie_factors[movie]
            - REGULARIZATION * user_factors[user]
        )

        movie_factors[movie] += LEARNING_RATE * (
            error * old_user_factors
            - REGULARIZATION * movie_factors[movie]
        )

    rmse = np.sqrt(total_squared_error / len(train_ratings))

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} "
        f"| Training RMSE: {rmse:.4f}"
    )

training_time = time.time() - start_time

print("\nTraining completed.")
print("Training time:", round(training_time, 2), "seconds")

# --------------------------------------------------
# 6. Save trained model
# --------------------------------------------------

model = {
    "global_mean": global_mean,
    "user_to_index": user_to_index,
    "movie_to_index": movie_to_index,
    "user_factors": user_factors,
    "movie_factors": movie_factors,
    "user_bias": user_bias,
    "movie_bias": movie_bias,
    "n_factors": N_FACTORS
}

model_path = os.path.join(
    MODEL_DIR,
    "collaborative_recommender.joblib"
)

joblib.dump(model, model_path)

print("\nModel saved successfully:")
print(model_path)

print("\n========== TRAINING SUMMARY ==========")
print("Users:", n_users)
print("Movies:", n_movies)
print("Latent factors:", N_FACTORS)
print("Epochs:", EPOCHS)
print("Final training RMSE:", round(rmse, 4))
print("Training time:", round(training_time, 2), "seconds")
