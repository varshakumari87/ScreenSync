
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RANDOM_SEED = 42
VALIDATION_RATIO = 0.20

print("Preparing ScreenSync validation dataset...")

# --------------------------------------------------
# 2. Load original training data
# --------------------------------------------------

ratings = pd.read_csv(
    "data/processed/ratings_train.csv"
)

print("Original training ratings:", len(ratings))

# --------------------------------------------------
# 3. Generate reproducible random split
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

indices = rng.permutation(len(ratings))

validation_size = int(
    len(ratings) * VALIDATION_RATIO
)

validation_indices = indices[:validation_size]

training_indices = indices[validation_size:]

# --------------------------------------------------
# 4. Create new datasets
# --------------------------------------------------

new_train = (
    ratings.iloc[training_indices]
    .reset_index(drop=True)
)

validation = (
    ratings.iloc[validation_indices]
    .reset_index(drop=True)
)

# --------------------------------------------------
# 5. Save datasets
# --------------------------------------------------

new_train.to_csv(
    "data/processed/ratings_train_final.csv",
    index=False
)

validation.to_csv(
    "data/processed/ratings_validation.csv",
    index=False
)

# --------------------------------------------------
# 6. Verify split
# --------------------------------------------------

print("\n========== VALIDATION SPLIT ==========")

print("New training ratings:", len(new_train))

print("Validation ratings:", len(validation))

print(
    "Training percentage:",
    round(len(new_train) / len(ratings) * 100, 2),
    "%"
)

print(
    "Validation percentage:",
    round(len(validation) / len(ratings) * 100, 2),
    "%"
)

# Check for overlapping user-movie pairs
train_pairs = set(
    zip(new_train["userId"], new_train["movieId"])
)

validation_pairs = set(
    zip(validation["userId"], validation["movieId"])
)

overlap = train_pairs & validation_pairs

print("Overlapping user-movie pairs:", len(overlap))

print("\nSaved:")
print("data/processed/ratings_train_final.csv")
print("data/processed/ratings_validation.csv")

print("\nValidation dataset preparation completed!")
