
import os
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

RATINGS_PATH = "data/raw/MovieLens/ml-1m/ratings.dat"
PROCESSED_DIR = "data/processed"

os.makedirs(PROCESSED_DIR, exist_ok=True)

# --------------------------------------------------
# 2. Load MovieLens ratings
# --------------------------------------------------

print("Loading MovieLens ratings dataset...")

ratings = pd.read_csv(
    RATINGS_PATH,
    sep="::",
    engine="python",
    names=["userId", "movieId", "rating", "timestamp"]
)

print("Original dataset shape:", ratings.shape)

# --------------------------------------------------
# 3. Clean the ratings
# --------------------------------------------------

ratings = ratings[["userId", "movieId", "rating"]].copy()

ratings.dropna(inplace=True)

ratings["userId"] = ratings["userId"].astype(int)
ratings["movieId"] = ratings["movieId"].astype(int)
ratings["rating"] = ratings["rating"].astype(float)

ratings = ratings[ratings["rating"].between(1, 5)]

ratings.drop_duplicates(
    subset=["userId", "movieId"],
    inplace=True
)

ratings.reset_index(drop=True, inplace=True)

# --------------------------------------------------
# 4. Split using NumPy (no scikit-learn)
# --------------------------------------------------

print("\nSplitting ratings into training and testing data...")

rng = np.random.default_rng(seed=42)

indices = rng.permutation(len(ratings))

test_size = int(len(ratings) * 0.20)

test_indices = indices[:test_size]
train_indices = indices[test_size:]

train_data = ratings.iloc[train_indices].copy()
test_data = ratings.iloc[test_indices].copy()

# --------------------------------------------------
# 5. Save datasets
# --------------------------------------------------

train_path = os.path.join(
    PROCESSED_DIR,
    "ratings_train.csv"
)

test_path = os.path.join(
    PROCESSED_DIR,
    "ratings_test.csv"
)

train_data.to_csv(train_path, index=False)
test_data.to_csv(test_path, index=False)

# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\n========== RATING DATA PREPARATION ==========")

print("Total ratings:", len(ratings))
print("Training ratings:", len(train_data))
print("Testing ratings:", len(test_data))

print("Unique users:", ratings["userId"].nunique())
print("Unique movies:", ratings["movieId"].nunique())

print("\nTraining data sample:")
print(train_data.head())

print("\nTesting data sample:")
print(test_data.head())

print("\nSaved files:")
print(train_path)
print(test_path)

print("\nRating data preparation completed successfully!")
