
import ast
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"

MOVIES_PATH = DATA_DIR / "screensync_content_dataset.csv"

FEATURES_PATH = DATA_DIR / "screensync_content_features.csv"

MODEL_PATH = ROOT_DIR / "models" / "content_recommender.joblib"


# ============================================================
# FEATURE WEIGHTS
# ============================================================

FEATURE_WEIGHTS = {
    "genres": 0.15,
    "keywords": 0.35,
    "overview": 0.35,
    "cast": 0.10,
    "director": 0.05
}


# ============================================================
# STOP WORDS
# ============================================================

STOP_WORDS = {
    "the", "a", "an", "and", "or", "but",
    "is", "are", "was", "were", "be", "been",
    "being", "to", "of", "in", "on", "at",
    "for", "from", "with", "by", "about",
    "into", "through", "after", "before",
    "during", "over", "under", "between",
    "he", "she", "they", "them", "his", "her",
    "their", "it", "its", "this", "that",
    "these", "those", "who", "which", "when",
    "where", "what", "how", "while", "as",
    "than", "then", "there", "here", "up",
    "down", "out", "off", "not", "no", "so",
    "can", "could", "would", "should", "will",
    "may", "might", "must", "have", "has",
    "had", "do", "does", "did", "done",
    "get", "gets", "got", "one", "two",
    "also", "just", "very", "much", "many"
}


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(value):
    if value is None:
        return ""

    if isinstance(value, float) and np.isnan(value):
        return ""

    text = str(value).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def parse_structured_value(value):
    if isinstance(value, (list, dict)):
        return value

    if value is None:
        return []

    if isinstance(value, float) and np.isnan(value):
        return []

    if not isinstance(value, str):
        return []

    value = value.strip()

    if not value:
        return []

    for parser in (json.loads, ast.literal_eval):
        try:
            result = parser(value)

            if isinstance(result, (list, dict)):
                return result

        except (ValueError, SyntaxError, TypeError):
            continue

    return []


def extract_names(value, limit=None):
    items = parse_structured_value(value)

    if isinstance(items, dict):
        items = [items]

    names = []

    for item in items:
        if isinstance(item, dict):
            name = item.get("name")

            if name:
                names.append(str(name))

        elif isinstance(item, str):
            names.append(item)

    if limit is not None:
        names = names[:limit]

    return " ".join(names)


def extract_director(value):
    items = parse_structured_value(value)

    if isinstance(items, dict):
        items = [items]

    directors = []

    for item in items:
        if not isinstance(item, dict):
            continue

        if item.get("job") == "Director":
            name = item.get("name")

            if name:
                directors.append(str(name))

    return " ".join(dict.fromkeys(directors))


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):
    words = clean_text(text).split()

    tokens = [
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
    ]

    bigrams = [
        tokens[index] + "_" + tokens[index + 1]
        for index in range(len(tokens) - 1)
    ]

    return tokens + bigrams


# ============================================================
# CUSTOM TF-IDF
# ============================================================

def build_tfidf(documents):

    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    vocabulary = {}

    for tokens in tokenized_documents:
        for token in tokens:
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)

    document_count = len(documents)
    vocabulary_size = len(vocabulary)

    matrix = np.zeros(
        (document_count, vocabulary_size),
        dtype=np.float32
    )

    document_frequency = np.zeros(
        vocabulary_size,
        dtype=np.float32
    )

    for row, tokens in enumerate(tokenized_documents):

        counts = {}

        for token in tokens:
            index = vocabulary[token]
            counts[index] = counts.get(index, 0) + 1

        for index, count in counts.items():

            matrix[row, index] = 1 + np.log(count)

            document_frequency[index] += 1

    if vocabulary_size == 0:
        return matrix, vocabulary

    idf = (
        np.log(
            (1 + document_count) /
            (1 + document_frequency)
        ) + 1
    )

    matrix *= idf

    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1

    matrix /= norms

    return matrix, vocabulary


# ============================================================
# COSINE SIMILARITY
# ============================================================

def calculate_similarity(matrix):

    similarity = matrix @ matrix.T

    return np.clip(
        similarity,
        0,
        1
    )


# ============================================================
# LOAD CORRECT DATASET
# ============================================================

def load_dataset():

    if not MOVIES_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {MOVIES_PATH}"
        )

    print("\nLoading movie dataset...")

    df = pd.read_csv(MOVIES_PATH)

    print("Movies loaded:", len(df))

    required_columns = [
        "movieId",
        "movielens_title"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    df = df.dropna(
        subset=["movieId", "movielens_title"]
    ).copy()

    df["movieId"] = pd.to_numeric(
        df["movieId"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["movieId"]
    )

    df["movieId"] = df["movieId"].astype(int)

    df = df.drop_duplicates(
        subset=["movieId"],
        keep="first"
    )

    df = df.reset_index(drop=True)

    print("Valid unique movies:", len(df))

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df):

    print("\nPreparing separate movie features...")

    features = pd.DataFrame()

    features["movieId"] = df["movieId"]

    features["movielens_title"] = (
        df["movielens_title"].fillna("").astype(str)
    )

    # Use MovieLens genres as the primary genre source.
    genre_column = (
        "movielens_genres"
        if "movielens_genres" in df.columns
        else "genres"
    )

    features["genres"] = (
        df[genre_column].fillna("").astype(str)
    )

    # Keywords
    if "keywords" in df.columns:
        features["keywords"] = df["keywords"].apply(
            extract_names
        )
    else:
        features["keywords"] = ""

    # Movie overview
    if "overview" in df.columns:
        features["overview"] = (
            df["overview"].fillna("").astype(str)
        )
    else:
        features["overview"] = ""

    # Cast
    if "cast" in df.columns:
        features["cast"] = df["cast"].apply(
            lambda value: extract_names(value, limit=5)
        )
    else:
        features["cast"] = ""

    # Director from crew
    if "crew" in df.columns:
        features["director"] = df["crew"].apply(
            extract_director
        )

    elif "director" in df.columns:
        features["director"] = df["director"].apply(
            extract_names
        )

    else:
        features["director"] = ""

    features.to_csv(
        FEATURES_PATH,
        index=False
    )

    print("Feature data saved:", FEATURES_PATH)

    return features


# ============================================================
# BUILD WEIGHTED SIMILARITY MATRIX
# ============================================================

def build_content_model(features):

    print("\nBuilding weighted content similarity...")

    movie_count = len(features)

    final_similarity = np.zeros(
        (movie_count, movie_count),
        dtype=np.float32
    )

    for feature_name, weight in FEATURE_WEIGHTS.items():

        print(f"\n{feature_name}: {weight * 100:.0f}%")

        documents = (
            features[feature_name]
            .fillna("")
            .tolist()
        )

        tfidf_matrix, vocabulary = build_tfidf(
            documents
        )

        print("Vocabulary size:", len(vocabulary))

        similarity = calculate_similarity(
            tfidf_matrix
        )

        final_similarity += similarity * weight

        del tfidf_matrix
        del similarity

    final_similarity = np.clip(
        final_similarity,
        0,
        1
    )

    np.fill_diagonal(
        final_similarity,
        0
    )

    return final_similarity


# ============================================================
# SAVE MODEL
# ============================================================

def save_model(features, similarity_matrix):

    print("\nSaving content recommendation model...")

    model = {
        "movie_ids": features["movieId"].to_numpy(),
        "movie_titles": features["movielens_title"].to_numpy(),
        "similarity_matrix": similarity_matrix
    }

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3
    )

    model_size = (
        MODEL_PATH.stat().st_size /
        (1024 * 1024)
    )

    print("\n" + "=" * 65)
    print("CONTENT MODEL TRAINING COMPLETED")
    print("=" * 65)

    print("Movies processed:", len(features))

    print(f"Model size: {model_size:.2f} MB")

    print("Model path:", MODEL_PATH)

    print("\nSaved model keys:")

    for key in model:
        print("-", key)

    print("\nFeature weights:")

    for feature, weight in FEATURE_WEIGHTS.items():
        print(f"{feature}: {weight * 100:.0f}%")

    print("\nScreenSync content model is ready!")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("SCREENSYNC WEIGHTED CONTENT RECOMMENDER")
    print("=" * 65)

    df = load_dataset()

    features = prepare_features(df)

    similarity_matrix = build_content_model(
        features
    )

    print(
        "\nFinal similarity matrix:",
        similarity_matrix.shape
    )

    save_model(
        features,
        similarity_matrix
    )


if __name__ == "__main__":
    main()
