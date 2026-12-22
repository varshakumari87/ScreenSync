ScreenSync – AI-Powered Hybrid Movie Recommendation System

ScreenSync is an AI-powered movie recommendation system that combines Collaborative Filtering and Content-Based Filtering to deliver personalized movie recommendations.

The project uses machine learning techniques to understand user preferences, analyze movie similarities, and generate relevant recommendations through a user-friendly web application.

Project Overview

Finding movies that match individual preferences can be difficult when thousands of movies are available.

ScreenSync addresses this problem using a hybrid recommendation approach that combines:

Collaborative Filtering to identify patterns in user ratings.

Content-Based Filtering to identify movies with similar characteristics.

Hybrid Recommendation to combine both approaches.

The system also provides movie discovery features, similar movie suggestions, and movie posters.

Features

1. Personalized Movie Recommendations

Recommends movies based on user rating patterns.

Uses collaborative filtering.

Combines collaborative and content-based scores.

2. Find Similar Movies

Finds movies similar to a selected movie.

Uses content-based similarity.

Considers movie metadata and textual features.

3. Movie Explorer

Explore available movies.

View movie information and posters.

Discover movies through an interactive interface.

4. Hybrid Recommendation Engine

Combines two recommendation techniques.

Uses configurable recommendation weights.

Produces personalized recommendations.

5. Interactive Web Application

Built using Streamlit.

Provides a user-friendly interface.

Includes recommendation, movie discovery, and information sections.

Technology Stack

Category

Technologies

Programming Language

Python

Data Processing

Pandas, NumPy

Machine Learning

Custom Matrix Factorization, TF-IDF

Model Storage

Joblib

Web Application

Streamlit

Frontend

React, Vite

Movie Metadata

TMDB API

Dataset

MovieLens 1M, TMDB

Recommendation System Architecture

ScreenSync uses a hybrid recommendation architecture.

1. Collaborative Filtering

Collaborative Filtering recommends movies based on similarities in user rating behavior.

The system uses a matrix factorization approach with:

User latent factors

Movie latent factors

User bias

Movie bias

Global rating mean

The predicted rating is calculated using:

[
\hat r_{ui} = \mu + b_u + b_i + P_u \cdot Q_i
]

Where:

(\hat r_{ui}) = Predicted rating

(\mu) = Global average rating

(b_u) = User bias

(b_i) = Movie bias

(P_u) = User latent factor vector

(Q_i) = Movie latent factor vector

2. Content-Based Filtering

Content-Based Filtering recommends movies based on movie characteristics.

The system uses TF-IDF-based text features and cosine similarity to identify similar movies.

Cosine similarity measures the similarity between two movie feature vectors.

3. Hybrid Recommendation

The hybrid model combines collaborative and content-based recommendations.

The weighted recommendation score is:

[
HybridScore = \alpha(CFScore) + (1-\alpha)(ContentScore)
]

Where:

CFScore = Collaborative Filtering score

ContentScore = Content-Based Filtering score

(\alpha) = Collaborative Filtering weight

The project evaluates different combinations of recommendation weights to identify a suitable hybrid configuration.

Dataset Information

MovieLens 1M Dataset

The project uses the MovieLens 1M dataset for collaborative filtering.

Dataset information:

1,000,209 user ratings

6,040 users

3,883 movies

Rating scale: 1 to 5

Dataset source:

https://grouplens.org/datasets/movielens/1m/

TMDB Dataset and API

TMDB movie metadata and API services are used for movie information and poster retrieval.

Website:

https://www.themoviedb.org/

API documentation:

https://developer.themoviedb.org/docs

Data Preparation

The project includes:

Rating data preparation

Movie metadata processing

Movie title matching

Release-year validation

Content feature preparation

Movie poster retrieval

Movie matching uses release-year validation to reduce incorrect matches.

Project Structure

ScreenSync/
│
├── backend/
│   └── main.py
│
├── data/
│   ├── raw/
│   │   └── MovieLens/
│   │       └── ml-1m/
│   │           └── movies.dat
│   │
│   └── processed/
│       ├── final_hybrid_evaluation.csv
│       ├── hybrid_validation_comparison.csv
│       ├── hybrid_weight_comparison.csv
│       ├── movie_posters.csv
│       ├── ratings_train_final.csv
│       ├── screensync_content_dataset.csv
│       ├── screensync_content_features.csv
│       └── year_validated_matches.csv
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── assets/
│   │   ├── components/
│   │   ├── data/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── models/
│   ├── collaborative_recommender.joblib
│   ├── collaborative_recommender_final.joblib
│   └── content_recommender.joblib
│
├── src/
│   ├── analyze_data.py
│   ├── build_collaborative_model.py
│   ├── build_content_model.py
│   ├── build_final_collaborative_model.py
│   ├── compare_hybrid_weights.py
│   ├── compare_recommenders.py
│   ├── evaluate_collaborative_model.py
│   ├── evaluate_final_collaborative_model.py
│   ├── evaluate_final_hybrid_model.py
│   ├── evaluate_hybrid_model.py
│   ├── fetch_movie_posters.py
│   ├── prepare_content_dataset.py
│   ├── prepare_rating_data.py
│   ├── prepare_validation_data.py
│   ├── recommend_collaborative.py
│   ├── recommend_content.py
│   ├── recommend_hybrid.py
│   └── streamlit_recommender.py
│
├── .env.example
├── .gitignore
├── requirements.txt
├── streamlit_app.py
└── README.md

Installation and Setup

1. Clone the Repository

git clone https://github.com/YOUR_USERNAME/ScreenSync.git
cd ScreenSync

Replace YOUR_USERNAME with your GitHub username.

2. Create a Virtual Environment

python -m venv venv

Activate it on Windows:

.\venv\Scripts\Activate.ps1

3. Install Dependencies

pip install -r requirements.txt

4. Configure TMDB API

Create a .env file in the project root.

Copy the contents of .env.example and add your own TMDB API Read Access Token.

TMDB_API_READ_ACCESS_TOKEN=your_tmdb_read_access_token_here

Get your API credentials from:

https://www.themoviedb.org/settings/api

Important: Never upload your .env file or expose your API token publicly.

5. Run the Application

streamlit run streamlit_app.py

The application will open in your browser.

Running Recommendation Scripts

Collaborative Filtering

python src/recommend_collaborative.py

Content-Based Filtering

python src/recommend_content.py

Hybrid Recommendations

python src/recommend_hybrid.py

Model Evaluation

python src/evaluate_final_hybrid_model.py

Model Evaluation

The project includes evaluation scripts to compare recommendation approaches.

Evaluation metrics include:

Precision@K

Recall@K

Hit Rate

RMSE

MAE

These metrics help evaluate recommendation relevance and rating prediction accuracy.

The project also includes scripts for comparing different hybrid recommendation weights.

Run the evaluation scripts to reproduce the latest results using the committed model files.

Future Improvements

Add user authentication and personalized profiles.

Improve recommendation quality using additional movie metadata.

Integrate a larger movie catalog.

Add advanced deep learning recommendation models.

Improve search and filtering functionality.

Deploy the application online.

Add user feedback to improve recommendations over time.

Disclaimer and Attribution

This product uses the TMDB API but is not endorsed or certified by TMDB.

MovieLens data is provided by GroupLens Research.

Author

ScreenSync Project

AI-powered hybrid movie recommendation system developed as a machine learning and full-stack development project.