
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# =====================================================
# PROJECT PATHS
# =====================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

CF_MODEL_PATH = MODEL_DIR / "collaborative_recommender_final.joblib"
CB_MODEL_PATH = MODEL_DIR / "content_recommender.joblib"

RATINGS_PATH = PROCESSED_DIR / "ratings_train_final.csv"
MOVIES_PATH = PROCESSED_DIR / "screensync_content_dataset.csv"
POSTER_PATH = PROCESSED_DIR / "movie_posters.csv"

MOVIELENS_PATH = (
    ROOT_DIR / "data" / "raw" / "MovieLens" / "ml-1m" / "movies.dat"
)


# =====================================================
# SCREEN SYNC RECOMMENDER
# =====================================================

class ScreenSyncRecommender:

    def __init__(self):

        print("Loading ScreenSync recommendation models...")

        # Check required files
        required_files = [
            CF_MODEL_PATH,
            CB_MODEL_PATH,
            RATINGS_PATH,
            MOVIES_PATH,
            MOVIELENS_PATH,
            POSTER_PATH
        ]

        for file_path in required_files:
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Required file not found: {file_path}"
                )

        # Load trained models
        self.cf_model = joblib.load(CF_MODEL_PATH)
        self.cb_model = joblib.load(CB_MODEL_PATH)

        # Load datasets
        self.ratings = pd.read_csv(RATINGS_PATH)
        self.movies = pd.read_csv(MOVIES_PATH)

        # Load MovieLens movie information
        self.all_movies = pd.read_csv(
            MOVIELENS_PATH,
            sep="::",
            engine="python",
            encoding="latin-1",
            names=["movieId", "title", "genres"]
        )

        # Standardize ID columns
        self.ratings["userId"] = self.ratings["userId"].astype(int)
        self.ratings["movieId"] = self.ratings["movieId"].astype(int)

        self.movies["movieId"] = self.movies["movieId"].astype(int)

        self.all_movies["movieId"] = (
            self.all_movies["movieId"].astype(int)
        )

        # Model dictionaries
        self.user_to_index = self.cf_model["user_to_index"]
        self.movie_to_index = self.cf_model["movie_to_index"]

        self.content_movie_ids = [
            int(movie_id)
            for movie_id in self.cb_model["movie_ids"]
        ]

        self.content_similarity = self.cb_model["similarity_matrix"]

        # Movie lookup
        self.movie_lookup = self.all_movies.set_index("movieId")

        self.content_movies = self.movies.set_index("movieId")

        # Content model movie index
        self.content_index = {
            movie_id: index
            for index, movie_id in enumerate(self.content_movie_ids)
        }

        # User rating history
        self.user_history = {
            int(user_id): group.set_index("movieId")["rating"].to_dict()
            for user_id, group in self.ratings.groupby("userId")
        }

        # Load poster URLs
        self.poster_lookup = self.build_poster_lookup()

        print("\nScreenSync models loaded successfully!")
        print("Users:", len(self.user_to_index))
        print("Collaborative movies:", len(self.movie_to_index))
        print("Content movies:", len(self.content_index))
        print("Movies with posters:", len(self.poster_lookup))

    # =================================================
    # POSTER LOOKUP
    # =================================================

    def build_poster_lookup(self):
        """
        Load poster URLs from movie_posters.csv.

        The CSV uses MovieLens movie IDs, so no additional
        TMDB ID mapping is required here.
        """

        poster_lookup = {}

        if not POSTER_PATH.exists():
            print("Warning: movie_posters.csv not found.")
            return poster_lookup

        poster_data = pd.read_csv(POSTER_PATH)

        required_columns = {"movieId", "poster_url"}

        if not required_columns.issubset(poster_data.columns):
            print("Warning: Required poster columns are missing.")
            return poster_lookup

        poster_data["movieId"] = pd.to_numeric(
            poster_data["movieId"],
            errors="coerce"
        )

        poster_data = poster_data.dropna(
            subset=["movieId", "poster_url"]
        )

        poster_data = poster_data.drop_duplicates(
            subset=["movieId"]
        )

        for _, row in poster_data.iterrows():

            movie_id = int(row["movieId"])

            poster_url = str(row["poster_url"]).strip()

            if poster_url.startswith("https://"):
                poster_lookup[movie_id] = poster_url

        print(
            f"Loaded {len(poster_lookup)} movie poster URLs."
        )

        return poster_lookup

    # =================================================
    # PREDICT USER RATING
    # =================================================

    def predict_rating(self, user_id, movie_id):

        model = self.cf_model

        user_index = self.user_to_index.get(user_id)
        movie_index = self.movie_to_index.get(movie_id)

        if user_index is None or movie_index is None:
            return None

        prediction = (
            model["global_mean"]
            + model["user_bias"][user_index]
            + model["movie_bias"][movie_index]
            + np.dot(
                model["user_factors"][user_index],
                model["movie_factors"][movie_index]
            )
        )

        return float(np.clip(prediction, 1, 5))

    # =================================================
    # CONTENT-BASED USER PROFILE
    # =================================================

    def get_content_scores(self, user_id):

        history = self.user_history.get(user_id, {})

        liked_movies = [
            movie_id
            for movie_id, rating in history.items()
            if rating >= 4 and movie_id in self.content_index
        ]

        scores = {}

        if not liked_movies:
            return scores

        for movie_id in liked_movies:

            index = self.content_index[movie_id]

            similarities = self.content_similarity[index]

            for candidate_id, candidate_index in self.content_index.items():

                if candidate_id == movie_id:
                    continue

                scores[candidate_id] = (
                    scores.get(candidate_id, 0)
                    + float(similarities[candidate_index])
                )

        if scores:

            max_score = max(scores.values())

            if max_score > 0:

                scores = {
                    movie_id: score / max_score
                    for movie_id, score in scores.items()
                }

        return scores

    # =================================================
    # HYBRID RECOMMENDATIONS
    # =================================================

    def recommend(self, user_id, top_n=10):

        user_id = int(user_id)
        top_n = int(top_n)

        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        if user_id not in self.user_to_index:
            raise ValueError(
                "User ID not found in the trained model."
            )

        history = self.user_history.get(user_id, {})

        content_scores = self.get_content_scores(user_id)

        recommendations = []

        for movie_id in self.movie_to_index:

            movie_id = int(movie_id)

            # Exclude previously rated movies
            if movie_id in history:
                continue

            predicted_rating = self.predict_rating(
                user_id, movie_id
            )

            if predicted_rating is None:
                continue

            collaborative_score = (
                predicted_rating - 1
            ) / 4

            content_score = content_scores.get(movie_id, 0)

            # Validated hybrid weights: 70% CF + 30% CB
            hybrid_score = (
                0.70 * collaborative_score
                + 0.30 * content_score
            )

            if movie_id not in self.movie_lookup.index:
                continue

            movie_info = self.movie_lookup.loc[movie_id]

            recommendations.append({

                "movieId": movie_id,

                "title": movie_info["title"],

                "genres": movie_info["genres"],

                "predicted_rating": round(
                    predicted_rating, 2
                ),

                "collaborative_score": round(
                    collaborative_score, 4
                ),

                "content_score": round(
                    content_score, 4
                ),

                "hybrid_score": round(
                    hybrid_score, 4
                ),

                "poster_url": self.poster_lookup.get(movie_id)

            })

        result = pd.DataFrame(recommendations)

        if result.empty:
            return result

        return (
            result.sort_values(
                by="hybrid_score",
                ascending=False
            )
            .head(top_n)
            .reset_index(drop=True)
        )

    # =================================================
    # FIND SIMILAR MOVIES
    # =================================================

    def get_similar_movies(self, movie_id, top_n=10):

        movie_id = int(movie_id)
        top_n = int(top_n)

        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        if movie_id not in self.content_index:
            return pd.DataFrame()

        index = self.content_index[movie_id]

        similarities = self.content_similarity[index]

        similar_indices = np.argsort(similarities)[::-1]

        results = []

        for similar_index in similar_indices:

            similar_movie_id = int(
                self.content_movie_ids[similar_index]
            )

            if similar_movie_id == movie_id:
                continue

            if similar_movie_id not in self.movie_lookup.index:
                continue

            movie_info = self.movie_lookup.loc[
                similar_movie_id
            ]

            results.append({

                "movieId": similar_movie_id,

                "title": movie_info["title"],

                "genres": movie_info["genres"],

                "similarity": round(
                    float(similarities[similar_index]), 4
                ),

                "poster_url": self.poster_lookup.get(
                    similar_movie_id
                )

            })

            if len(results) >= top_n:
                break

        return pd.DataFrame(results)
