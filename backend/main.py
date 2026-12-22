
import json

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.streamlit_recommender import ScreenSyncRecommender


# =====================================================
# APPLICATION
# =====================================================

app = FastAPI(
    title="ScreenSync API",
    description="AI-powered hybrid movie recommendation system",
    version="1.0.0",
)


# =====================================================
# CORS CONFIGURATION
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# LOAD RECOMMENDER ONCE
# =====================================================

recommender = None


def get_recommender():
    global recommender

    if recommender is None:
        recommender = ScreenSyncRecommender()

    return recommender


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/")
def home():
    return {
        "message": "Welcome to ScreenSync API",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "ScreenSync",
        "version": "1.0.0",
    }


# =====================================================
# HYBRID RECOMMENDATIONS
# =====================================================

@app.get("/api/recommendations/{user_id}")
def get_recommendations(
    user_id: int,
    top_n: int = Query(default=10, ge=1, le=50),
):
    try:
        engine = get_recommender()

        results = engine.recommend(
            user_id=user_id,
            top_n=top_n,
        )

        movies = json.loads(
            results.to_json(orient="records")
        )

        return {
            "success": True,
            "user_id": user_id,
            "count": len(movies),
            "recommendation_type": "hybrid",
            "hybrid_weights": {
                "collaborative_filtering": 0.70,
                "content_based": 0.30,
            },
            "movies": movies,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error),
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )


# =====================================================
# SIMILAR MOVIES
# =====================================================

@app.get("/api/similar/{movie_id}")
def get_similar_movies(
    movie_id: int,
    top_n: int = Query(default=10, ge=1, le=50),
):
    try:
        engine = get_recommender()

        results = engine.get_similar_movies(
            movie_id=movie_id,
            top_n=top_n,
        )

        movies = json.loads(
            results.to_json(orient="records")
        )

        if not movies:
            raise HTTPException(
                status_code=404,
                detail="Movie not found in the content-based model.",
            )

        return {
            "success": True,
            "movie_id": movie_id,
            "count": len(movies),
            "movies": movies,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )
