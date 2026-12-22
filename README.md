# 🎬 ScreenSync
### AI-Powered Hybrid Movie Recommendation System

<p align="center">
  <strong>Discover movies you'll love with intelligent recommendations.</strong>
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
  <a href="https://github.com/varshakumari87/ScreenSync">GitHub Repository</a>
</p>

---

## ✨ Overview

**ScreenSync** is an AI-powered movie recommendation system that combines **Collaborative Filtering** and **Content-Based Filtering** to generate personalized movie recommendations.

Instead of relying on a single recommendation technique, ScreenSync uses a hybrid approach to understand user rating patterns and movie characteristics.

The goal is to make movie discovery smarter, more personalized, and more enjoyable.

## 🚀 Key Features

| Feature | Description |
|---|---|
| 🎯 Personalized Recommendations | Suggests movies based on user rating patterns. |
| 🤝 Collaborative Filtering | Uses matrix factorization to learn user and movie preferences. |
| 🎥 Content-Based Recommendations | Finds movies with similar characteristics using TF-IDF and cosine similarity. |
| 🧠 Hybrid Recommendation Engine | Combines collaborative and content-based recommendation scores. |
| 🔍 Find Similar Movies | Discovers movies similar to a selected title. |
| 🍿 Movie Explorer | Browse movies and explore their information. |
| 🖼️ Movie Posters | Displays movie posters using TMDB data. |
| 📊 Model Evaluation | Evaluates recommendation quality using standard ML metrics. |

## 🧠 How the Recommendation System Works

ScreenSync combines three recommendation approaches.

### 1. Collaborative Filtering

Collaborative Filtering learns from user-item rating patterns.

The project uses **Matrix Factorization** with user and movie latent factors, along with user and movie biases.

Predicted rating:

\[
\hat r_{ui} = \mu + b_u + b_i + P_u \cdot Q_i
\]

Where:

- \(\hat r_{ui}\): Predicted rating for user \(u\) and movie \(i\)
- \(\mu\): Global average rating
- \(b_u\): User bias
- \(b_i\): Movie bias
- \(P_u\): User latent factor vector
- \(Q_i\): Movie latent factor vector

### 2. Content-Based Filtering

Content-Based Filtering recommends movies based on their characteristics.

The system uses:

- Movie metadata and textual features
- TF-IDF feature representation
- Cosine similarity

It identifies movies with similar content and characteristics.

### 3. Hybrid Recommendation

The hybrid engine combines the outputs of both recommendation approaches.

\[
HybridScore = \alpha(CFScore) + (1-\alpha)(ContentScore)
\]

Where:

- CFScore: Collaborative Filtering score
- ContentScore: Content-Based Filtering score
- \(\alpha\): Weight assigned to Collaborative Filtering

The project evaluates different combinations of recommendation weights to identify a suitable configuration.

## 🏗️ System Architecture

```text
              USER
                |
                v
        Movie Recommendation App
                |
                v
        Recommendation Engine
                |
        +-------+-------+
        |               |
        v               v
 Collaborative      Content-Based
  Filtering          Filtering
        |               |
        v               v
 Matrix              TF-IDF
 Factorization       Features
        |               |
        v               v
 User-Movie         Cosine
 Rating Patterns    Similarity
        |               |
        +-------+-------+
                |
                v
        Hybrid Scoring
                |
                v
     Personalized Recommendations
                |
                v
          MOVIE RESULTS
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Matrix Factorization, TF-IDF, Cosine Similarity |
| Model Storage | Joblib |
| Main Application | Streamlit |
| Frontend | React, Vite |
| Backend API | FastAPI |
| Movie Metadata | TMDB API |
| Dataset | MovieLens 1M |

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
```

## 📊 Dataset Information

### MovieLens 1M

The project uses the MovieLens 1M dataset for collaborative filtering.

| Dataset Information | Value |
|---|---:|
| User ratings | 1,000,209 |
| Users | 6,040 |
| Movies | 3,883 |
| Rating scale | 1–5 |

Dataset: [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)

### TMDB

TMDB metadata and API services are used for movie information and poster retrieval.

- [TMDB Website](https://www.themoviedb.org/)
- [TMDB API Documentation](https://developer.themoviedb.org/docs)

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or compatible version
- Git
- Node.js and npm (for the React frontend)

### 1. Clone the Repository

```bash
git clone https://github.com/varshakumari87/ScreenSync.git
cd ScreenSync
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure TMDB API

Create a `.env` file in the project root.

Copy the contents of `.env.example` and add your TMDB API Read Access Token:

```env
TMDB_API_READ_ACCESS_TOKEN=your_tmdb_read_access_token_here
```

Get your credentials from [TMDB API Settings](https://www.themoviedb.org/settings/api).

**Important:** Never commit your `.env` file or expose your API token publicly.

### 5. Run the Streamlit Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser.

### 6. Run the React Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

## 🧪 Model Evaluation

ScreenSync includes evaluation scripts for comparing recommendation approaches.

The project evaluates:

| Metric | Purpose |
|---|---|
| Precision@K | Measures the proportion of relevant recommendations. |
| Recall@K | Measures how many relevant items are retrieved. |
| Hit Rate | Measures whether at least one relevant item appears in recommendations. |
| RMSE | Measures rating prediction error. |
| MAE | Measures average absolute prediction error. |

Run the evaluation:

```bash
python src/evaluate_final_hybrid_model.py
```

Compare recommendation weights:

```bash
python src/compare_hybrid_weights.py
```

Run individual recommendation scripts:

```bash
python src/recommend_collaborative.py
python src/recommend_content.py
python src/recommend_hybrid.py
```

## 📸 Application Screenshots

Screenshots of the application will be added here.

<!-- Add screenshots after creating the docs/screenshots folder.
Example:
![ScreenSync Home](docs/screenshots/home.png)
![Movie Recommendations](docs/screenshots/recommendations.png)
-->

## 🔮 Future Improvements

- Improve recommendation quality with additional movie features.
- Add user authentication and personalized profiles.
- Integrate a larger movie catalog.
- Explore deep learning-based recommendation techniques.
- Improve movie search and filtering.
- Deploy the application online.
- Incorporate user feedback into recommendation improvements.

## 🎓 Learning Outcomes

Through ScreenSync, the project explores:

- Building recommendation systems using Machine Learning.
- Understanding Collaborative Filtering and Matrix Factorization.
- Implementing Content-Based Filtering.
- Combining multiple models using a hybrid approach.
- Preparing and processing real-world datasets.
- Evaluating recommendation systems using quantitative metrics.
- Integrating ML models into web applications.

## 🙌 Acknowledgements

- [GroupLens Research](https://grouplens.org/) for the MovieLens dataset.
- [TMDB](https://www.themoviedb.org/) for movie metadata and poster services.

This product uses the TMDB API but is not endorsed or certified by TMDB.

---

<p align="center">
  <strong>ScreenSync — Discover. Explore. Recommend. 🎬</strong>
</p>

<p align="center">
  Developed as an AI and Machine Learning project.
</p>
