# 🎬 ScreenSync
### AI-Powered Hybrid Movie Recommendation System

<p align="center">
  <strong>Your taste. Your movies. Your AI-powered recommendations.</strong>
  <br/>
  Discover movies you'll love with intelligent hybrid recommendation technology.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine_Learning-FF6F00?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB" />
  <img src="https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
</p>

<p align="center">
  <a href="https://github.com/varshakumari87/ScreenSync">
    <strong>View on GitHub</strong>
  </a>
</p>

---

## 📌 Overview

**ScreenSync** is an AI-powered hybrid movie recommendation system that combines Collaborative Filtering and Content-Based Filtering to generate personalized movie recommendations.

The system learns from historical user ratings and movie characteristics to suggest movies that users may enjoy.

Unlike traditional recommendation systems that rely on a single approach, ScreenSync combines two recommendation techniques to provide a more comprehensive movie discovery experience.

### 🎯 Project Objectives

- Build an intelligent movie recommendation system.
- Understand user preferences through historical ratings.
- Discover similar movies using movie metadata.
- Combine multiple recommendation techniques.
- Evaluate recommendation performance using machine learning metrics.
- Develop an interactive movie discovery application.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🎯 Personalized Recommendations | Recommends movies based on user rating patterns. |
| 🤝 Collaborative Filtering | Learns user and movie preferences using Matrix Factorization. |
| 🎥 Content-Based Filtering | Finds similar movies using TF-IDF and Cosine Similarity. |
| 🧠 Hybrid Recommendation | Combines collaborative and content-based recommendation scores. |
| 🔍 Find Similar Movies | Discovers movies similar to a selected movie. |
| 🍿 Movie Explorer | Search and explore movies from the dataset. |
| 🖼️ Movie Posters | Displays movie posters using TMDB data. |
| 📊 Model Evaluation | Evaluates recommendation quality using standard metrics. |
| 🎨 Interactive UI | Provides an interactive Streamlit movie discovery interface. |

---

## 📸 Application Screenshots

Explore the ScreenSync application.

### 🏠 1. Personalized Movie Discovery

![ScreenSync Home](docs/screenshots/home.png)

### ⭐ 2. Personalized Recommendations

![ScreenSync Recommendations](docs/screenshots/recommendations.png)

### 🎞️ 3. Find Similar Movies

![ScreenSync Similar Movies](docs/screenshots/similar-movies.png)

### 🔍 4. Movie Explorer

![ScreenSync Movie Explorer](docs/screenshots/movie-explorer.png)

### 🧠 5. About ScreenSync

![ScreenSync About](docs/screenshots/about.png)

---

## 🧠 Recommendation System Architecture

ScreenSync combines three stages:

1. Collaborative Filtering
2. Content-Based Filtering
3. Hybrid Recommendation

### 1. Collaborative Filtering

Collaborative Filtering learns from user-item rating patterns.

The project uses **Biased Matrix Factorization** to learn latent representations of users and movies.

Predicted rating:

\[
\hat r_{ui} = \mu + b_u + b_i + P_u \cdot Q_i
\]

Where:

- \(\hat r_{ui}\): Predicted rating for user \(u\) and movie \(i\).
- \(\mu\): Global average rating.
- \(b_u\): User bias.
- \(b_i\): Movie bias.
- \(P_u\): User latent factor vector.
- \(Q_i\): Movie latent factor vector.

### 2. Content-Based Filtering

Content-Based Filtering recommends movies based on their characteristics.

The project uses:

- Movie genres
- Keywords
- Cast and director information
- Movie descriptions and metadata
- TF-IDF feature representation
- Cosine similarity

Cosine similarity measures how closely two movie feature vectors are related.

### 3. Hybrid Recommendation

The hybrid recommendation engine combines both approaches.

\[
HybridScore = \alpha(CFScore) + (1-\alpha)(ContentScore)
\]

Where:

- CFScore: Collaborative Filtering score.
- ContentScore: Content-Based Filtering score.
- \(\alpha\): Weight assigned to Collaborative Filtering.

The project evaluated different weight combinations and selected **70% Collaborative Filtering and 30% Content-Based Filtering** based on validation comparisons.

### 🔄 Recommendation Workflow

```text
             USER
               |
               v
       MovieLens User ID
               |
               v
      Recommendation Engine
               |
        +------+------+
        |             |
        v             v
  Collaborative   Content-Based
   Filtering       Filtering
        |             |
        v             v
 Matrix            TF-IDF
 Factorization     Features
        |             |
        v             v
 Predicted         Cosine
 Ratings           Similarity
        |             |
        +------+------+
               |
               v
         Hybrid Scoring
               |
               v
      Personalized Movies
               |
               v
        RECOMMENDATIONS
```

---

## 🏗️ System Architecture

| Component | Responsibility |
|---|---|
| Data Processing | Loads and prepares movie and rating datasets. |
| Collaborative Model | Learns user and movie latent factors. |
| Content Model | Generates movie feature representations and similarity scores. |
| Hybrid Engine | Combines recommendation scores. |
| Streamlit Application | Provides interactive recommendation features. |
| React Frontend | Provides an additional frontend interface. |
| FastAPI Backend | Provides the backend API implementation. |
| TMDB Integration | Retrieves movie posters and metadata. |

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Matrix Factorization, TF-IDF |
| Similarity | Cosine Similarity |
| Model Storage | Joblib |
| Main Application | Streamlit |
| Frontend | React, Vite |
| Backend | FastAPI |
| Movie Metadata | TMDB API |
| Dataset | MovieLens 1M |

---

## 📂 Project Structure

```text
ScreenSync/
│
├── backend/
│   └── main.py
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
│       └── screensync_content_dataset.csv
│
├── docs/
│   └── screenshots/
│       ├── home.png
│       ├── recommendations.png
│       ├── similar-movies.png
│       ├── movie-explorer.png
│       └── about.png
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
├── README.md
├── requirements.txt
└── streamlit_app.py
```

---

## 📊 Dataset Information

### MovieLens 1M Dataset

ScreenSync uses the MovieLens 1M dataset for collaborative filtering.

| Dataset Information | Value |
|---|---:|
| Total Ratings | 1,000,209 |
| Users | 6,040 |
| Movies | 3,883 |
| Rating Scale | 1–5 |

Dataset: [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)

### TMDB

TMDB API services are used to retrieve movie poster information and metadata.

- [TMDB Website](https://www.themoviedb.org/)
- [TMDB API Documentation](https://developer.themoviedb.org/docs)

---

## 📈 Model Evaluation

ScreenSync includes evaluation scripts for comparing recommendation approaches.

| Metric | Description |
|---|---|
| Precision@K | Measures the proportion of recommended movies that are relevant. |
| Recall@K | Measures how many relevant movies are retrieved. |
| Hit Rate | Measures whether at least one relevant movie appears in the recommendations. |
| RMSE | Measures rating prediction error. |
| MAE | Measures average absolute prediction error. |

### Hybrid Weight Comparison

The project evaluated different collaborative and content-based weight combinations.

| CF Weight | Content Weight | Precision@10 | Recall@10 | Hit Rate |
|---:|---:|---:|---:|---:|
| 100% | 0% | 0.0432 | 0.0323 | 0.2872 |
| 90% | 10% | 0.0568 | 0.0409 | 0.3818 |
| **70%** | **30%** | **0.0669** | **0.0538** | **0.3986** |
| 50% | 50% | 0.0645 | 0.0434 | 0.3682 |
| 30% | 70% | 0.0534 | 0.0383 | 0.3243 |

The 70:30 combination performed best among the tested configurations in this validation comparison.

**Note:** These are validation results, not the final test-set results. Rerun the final evaluation scripts to reproduce current test metrics after model updates.

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or compatible version
- Git
- Node.js and npm (for the React frontend)

### Step 1: Clone the Repository

```bash
git clone https://github.com/varshakumari87/ScreenSync.git
cd ScreenSync
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure TMDB API

Create a `.env` file in the project root.

Copy the contents of `.env.example` and add your TMDB API Read Access Token.

```env
TMDB_API_READ_ACCESS_TOKEN=your_tmdb_read_access_token_here
```

Get your API credentials from:

[TMDB API Settings](https://www.themoviedb.org/settings/api)

**Security:** Never upload your `.env` file or expose your API token publicly.

### Step 5: Run the Streamlit Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser.

### Step 6: Run the React Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

---

## 🧪 Running Recommendation Scripts

### Collaborative Filtering

```bash
python src/recommend_collaborative.py
```

### Content-Based Filtering

```bash
python src/recommend_content.py
```

### Hybrid Recommendations

```bash
python src/recommend_hybrid.py
```

### Compare Hybrid Weights

```bash
python src/compare_hybrid_weights.py
```

### Evaluate Hybrid Model

```bash
python src/evaluate_final_hybrid_model.py
```

---

## 🔮 Future Improvements

- Improve recommendation relevance using additional movie features.
- Add user authentication and personalized profiles.
- Explore deep learning-based recommendation techniques.
- Improve movie search and filtering.
- Integrate a larger movie catalog.
- Incorporate user feedback into recommendations.
- Deploy the application online.

---

## 🎓 Learning Outcomes

Through ScreenSync, this project explores:

- Building recommendation systems using Machine Learning.
- Understanding Collaborative Filtering and Matrix Factorization.
- Implementing Content-Based Filtering.
- Combining multiple recommendation models using hybrid scoring.
- Preparing and processing real-world datasets.
- Evaluating recommendation systems using quantitative metrics.
- Integrating machine learning models into interactive applications.
- Working with external movie metadata APIs.

---

## 🙌 Acknowledgements

- [GroupLens Research](https://grouplens.org/) for the MovieLens dataset.
- [TMDB](https://www.themoviedb.org/) for movie metadata and poster services.
- Streamlit for the interactive application framework.
- The open-source Python ecosystem.

This product uses the TMDB API but is not endorsed or certified by TMDB.

---

<p align="center">
  <strong>🎬 ScreenSync — Discover. Explore. Recommend.</strong>
  <br/>
  Built with Python, Machine Learning and AI.
</p>
