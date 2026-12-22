
import ast
import re
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "screensync_content_dataset.csv"
)

FEATURES_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "screensync_content_features.csv"
)

MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "content_recommender.joblib"
)


# ============================================================
# TEXT PROCESSING SETTINGS
# ============================================================

STOP_WORDS = {
    "the", "a", "an", "and", "or", "but",
    "of", "in", "on", "at", "to", "for",
    "with", "from", "by", "is", "are",
    "was", "were", "be", "been", "being",
    "this", "that", "these", "those",
    "it", "its", "as", "into", "their",
    "his", "her", "he", "she", "they",
    "them", "who", "what", "when", "where",
    "which", "while", "after", "before",
    "about", "through", "during", "over",
    "under", "up", "down", "out", "off",
    "not", "no", "so", "if", "then",
    "than", "too", "very", "can", "could",
    "would", "should", "will", "just",
    "also", "one", "two", "three"
}

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


# ============================================================
# JSON / METADATA HELPERS
# ============================================================

def parse_json_column(value):

    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    try:
        return json.loads(value)

    except (ValueError, TypeError):

        try:
            return ast.literal_eval(value)

        except (ValueError, SyntaxError):
            return []


def extract_names(value, limit=None):

    items = parse_json_column(value)

    names = []

    for item in items:

        if isinstance(item, dict):

            name = item.get("name")

            if name:
                names.append(str(name))

    if limit is not None:
        names = names[:limit]

    return names


def extract_director(value):

    crew = parse_json_column(value)

    for person in crew:

        if not isinstance(person, dict):
            continue

        if person.get("job") == "Director":

            return str(
                person.get("name", "")
            )

    return ""


def extract_top_cast(value, limit=5):

    cast = parse_json_column(value)

    names = []

    for person in cast[:limit]:

        if isinstance(person, dict):

            name = person.get("name")

            if name:
                names.append(str(name))

    return names


def safe_text(value):

    if pd.isna(value):
        return ""

    return str(value)


# ============================================================
# BUILD MOVIE CONTENT
# ============================================================

def build_movie_content(row):

    genres = extract_names(
        row.get("genres", "")
    )

    keywords = extract_names(
        row.get("keywords", "")
    )

    cast = extract_top_cast(
        row.get("cast", ""),
        limit=5
    )

    director = extract_director(
        row.get("crew", "")
    )

    overview = safe_text(
        row.get("overview", "")
    )

    tagline = safe_text(
        row.get("tagline", "")
    )

    # Repeat important metadata to give it more weight.

    content_parts = []

    content_parts.extend(genres * 2)

    content_parts.extend(keywords * 2)

    content_parts.extend(cast)

    if director:
        content_parts.extend([director] * 2)

    content_parts.append(overview)

    content_parts.append(tagline)

    return " ".join(content_parts)


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):

    text = str(text).lower()

    tokens = TOKEN_PATTERN.findall(text)

    tokens = [
        token
        for token in tokens
        if token not in STOP_WORDS
        and len(token) > 1
    ]

    return tokens


# ============================================================
# BUILD TF-IDF MATRIX
# ============================================================

def build_tfidf_matrix(documents):

    print("\nBuilding TF-IDF vocabulary...")

    tokenized_documents = []

    document_frequency = Counter()

    for document in documents:

        tokens = tokenize(document)

        # Generate unigrams and bigrams.

        features = list(tokens)

        bigrams = [
            tokens[i] + "_" + tokens[i + 1]
            for i in range(len(tokens) - 1)
        ]

        features.extend(bigrams)

        tokenized_documents.append(features)

        document_frequency.update(
            set(features)
        )

    vocabulary = {
        word: index
        for index, word in enumerate(
            sorted(document_frequency.keys())
        )
    }

    total_documents = len(documents)

    total_features = len(vocabulary)

    print("Vocabulary size:", total_features)

    print("\nCreating TF-IDF matrix...")

    matrix = np.zeros(
        (total_documents, total_features),
        dtype=np.float32
    )

    for document_index, tokens in enumerate(
        tokenized_documents
    ):

        term_counts = Counter(tokens)

        total_terms = len(tokens)

        if total_terms == 0:
            continue

        for word, count in term_counts.items():

            word_index = vocabulary[word]

            tf = count / total_terms

            df = document_frequency[word]

            idf = np.log(
                (1 + total_documents)
                / (1 + df)
            ) + 1

            matrix[
                document_index,
                word_index
            ] = tf * idf

    # L2 normalization.

    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1

    matrix = matrix / norms

    return matrix, vocabulary


# ============================================================
# CALCULATE COSINE SIMILARITY
# ============================================================

def calculate_similarity(tfidf_matrix):

    print("\nCalculating cosine similarity...")

    similarity_matrix = (
        tfidf_matrix @ tfidf_matrix.T
    )

    similarity_matrix = np.clip(
        similarity_matrix,
        0,
        1
    )

    return similarity_matrix.astype(
        np.float32
    )


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    print("=" * 60)

    print("ScreenSync Content-Based Recommendation Model")

    print("=" * 60)

    # --------------------------------------------------------
    # Check dataset
    # --------------------------------------------------------

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Content dataset not found: {DATA_PATH}"
        )

    print("\nLoading content dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Movies loaded:", len(df))

    # --------------------------------------------------------
    # Validate required columns
    # --------------------------------------------------------

    required_columns = [
        "movieId",
        "movielens_title",
        "genres",
        "keywords",
        "cast",
        "crew",
        "overview",
        "tagline"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # Remove invalid and duplicate movies
    # --------------------------------------------------------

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
        subset=["movieId"]
    ).reset_index(drop=True)

    print("Valid unique movies:", len(df))

    # --------------------------------------------------------
    # Build content documents
    # --------------------------------------------------------

    print("\nBuilding movie content documents...")

    df["content"] = df.apply(
        build_movie_content,
        axis=1
    )

    # Save content features for inspection.

    FEATURES_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df[
        ["movieId", "movielens_title", "content"]
    ].to_csv(
        FEATURES_PATH,
        index=False
    )

    print(
        "Content features saved:",
        FEATURES_PATH
    )

    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    documents = df["content"].tolist()

    tfidf_matrix, vocabulary = build_tfidf_matrix(
        documents
    )

    print(
        "TF-IDF matrix shape:",
        tfidf_matrix.shape
    )

    # --------------------------------------------------------
    # Similarity
    # --------------------------------------------------------

    similarity_matrix = calculate_similarity(
        tfidf_matrix
    )

    print(
        "Similarity matrix shape:",
        similarity_matrix.shape
    )

    # --------------------------------------------------------
    # SAVE COMPACT MODEL
    # --------------------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Only save components required for inference.
    # TF-IDF matrix and vocabulary are not needed
    # after the similarity matrix has been calculated.

    model_data = {

        "movie_ids": df["movieId"].tolist(),

        "movie_titles": df[
            "movielens_title"
        ].tolist(),

        "similarity_matrix": similarity_matrix

    }

    print("\nSaving compact content model...")

    joblib.dump(
        model_data,
        MODEL_PATH,
        compress=3
    )

    # --------------------------------------------------------
    # TRAINING SUMMARY
    # --------------------------------------------------------

    model_size_mb = (
        MODEL_PATH.stat().st_size / (1024 * 1024)
    )

    print("\n" + "=" * 60)

    print("CONTENT MODEL TRAINING COMPLETED!")

    print("=" * 60)

    print("Movies processed:", len(df))

    print("TF-IDF features:", len(vocabulary))

    print(
        "Similarity matrix:",
        similarity_matrix.shape
    )

    print(
        "Saved model size:",
        round(model_size_mb, 2),
        "MB"
    )

    print("Model path:", MODEL_PATH)

    print("\nSaved model keys:")

    for key in model_data:
        print("-", key)

    print("\nTF-IDF matrix and vocabulary were not saved.")

    print("ScreenSync compact content model is ready!")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
