# 🎬 ScreenSync – AI-Powered Hybrid Movie Recommendation System

ScreenSync is an AI-powered movie recommendation system that helps users discover movies based on their interests, viewing preferences, and movie similarities.

It combines **Collaborative Filtering** and **Content-Based Filtering** to generate personalized movie recommendations. The project also provides movie discovery, similar-movie search, and an interactive interface built with Streamlit.

---

## 📌 Project Overview

Finding movies that match individual preferences can be challenging when thousands of movies are available.

ScreenSync addresses this problem through a hybrid recommendation approach that combines:

- User rating patterns using Collaborative Filtering.
- Movie metadata using Content-Based Filtering.
- Similarity calculations to identify related movies.
- A weighted hybrid scoring mechanism to combine recommendations.

The system uses the MovieLens 1M dataset and movie metadata, with TMDB integration for movie posters and related information.

## 🎯 Project Objectives

- Build a personalized movie recommendation system.
- Understand user preferences through historical movie ratings.
- Discover similar movies using movie metadata.
- Combine collaborative and content-based recommendation techniques.
- Evaluate recommendation performance using machine learning metrics.
- Develop an interactive movie discovery application.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🎯 For You | Provides personalized movie recommendations. |
| 🤖 Hybrid Recommendations | Combines collaborative and content-based filtering. |
| 🔍 Find Similar Movies | Discovers movies similar to a selected movie. |
| 🍿 Movie Explorer | Allows users to explore movies from the dataset. |
| 🖼️ Movie Posters | Displays movie posters using TMDB data. |
| 📊 Model Evaluation | Evaluates recommendation quality using standard metrics. |
| 🎨 Interactive UI | Provides an interactive Streamlit movie discovery interface. |

---

## 📸 Application Screenshots

Explore the ScreenSync application.

### 🏠 Home / For You

![ScreenSync Home](docs/screenshots/home.png)

### 🎯 Personalized Recommendations

![ScreenSync Recommendations](docs/screenshots/recommendations.png)

### 🔍 Similar Movies

![ScreenSync Similar Movies](docs/screenshots/similar-movies.png)

### 🍿 Movie Explorer

![ScreenSync Movie Explorer](docs/screenshots/movie-explorer.png)

### ℹ️ About ScreenSync

![ScreenSync About](docs/screenshots/about.png)

---

## 🧠 AI and Machine Learning Approach

ScreenSync uses a hybrid recommendation architecture.

### 1. Collaborative Filtering

Collaborative Filtering recommends movies by learning patterns from user rating behavior.

The project uses a Matrix Factorization approach to learn:

- User latent factors.
- Movie latent factors.
- User bias.
- Movie bias.
- Global rating mean.

The predicted rating is calculated using:

\[
\hat r_{ui} =
\mu + b_u + b_i + p_u^Tq_i
\]

Where:

- \(\mu\) = Global average rating.
- \(b_u\) = User bias.
- \(b_i\) = Movie bias.
- \(p_u\) = User latent factor vector.
- \(q_i\) = Movie latent factor vector.

The model learns hidden relationships between users and movies from historical ratings.

### 2. Content-Based Filtering

Content-Based Filtering recommends movies based on their characteristics.

The content recommendation model uses movie features such as:

- Genres.
- Keywords.
- Overview.
- Cast.
- Director.

TF-IDF is used to represent movie information as numerical feature vectors. Cosine similarity measures the similarity between movies.

The content feature weights are:

| Feature | Weight |
|---|---:|
| Genres | 15% |
| Keywords | 35% |
| Overview | 35% |
| Cast | 10% |
| Director | 5% |

The resulting similarity scores help identify movies with related content.

### 3. Hybrid Recommendation System

ScreenSync combines both recommendation approaches using a weighted scoring mechanism.

The selected configuration is:

| Recommendation Technique | Weight |
|---|---:|
| Collaborative Filtering | 70% |
| Content-Based Filtering | 30% |

Hybrid scoring:

\[
S_{hybrid} =
0.70S_{CF} + 0.30S_{CB}
\]

Where:

- \(S_{CF}\) = Normalized collaborative filtering score.
- \(S_{CB}\) = Content-based similarity score.

The 70:30 configuration achieved the best performance among the five configurations tested on the validation dataset.

---

## 🏗️ System Architecture

```text
                 USER
                   |
                   v
          Streamlit Application
                   |
          +--------+--------+
          |                 |
          v                 v
   User Preferences    Movie Selection
          |                 |
          v                 v
   Collaborative       Content-Based
    Filtering           Filtering
          |                 |
          v                 v
   Matrix Factorization  TF-IDF Features
          |                 |
          v                 v
   Rating Prediction   Cosine Similarity
          |                 |
          +--------+--------+
                   |
                   v
          Hybrid Recommendation
               (70:30)
                   |
                   v
          Top 10 Recommendations
                   |
                   v
          Movie Posters and Details
```

---

## 📊 Dataset Information

ScreenSync uses the **MovieLens 1M Dataset** for collaborative recommendation experiments.

| Dataset Information | Details |
|---|---:|
| Total ratings | 1,000,209 |
| Users | 6,040 |
| Movies | 3,883 |
| Rating scale | 1–5 |

The content-based recommendation model uses a processed movie metadata dataset containing 794 unique valid movies.

Movie metadata and poster information are integrated using TMDB.

### Dataset Preparation

The data processing workflow includes:

1. Loading movie ratings and movie metadata.
2. Cleaning and preprocessing movie information.
3. Preparing user-rating histories.
4. Splitting ratings into training, validation, and test datasets.
5. Generating numerical movie features.
6. Preparing data for recommendation model training and evaluation.

### Dataset Split

| Dataset | Ratings |
|---|---:|
| Training | 640,135 |
| Validation | 160,033 |
| Test | 200,041 |

The training, validation, and test datasets contain no overlapping user–movie rating pairs.

---

## 📈 Model Evaluation

ScreenSync evaluates recommendation quality using standard information retrieval and prediction metrics.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Precision@10 | Proportion of the top 10 recommended movies that are relevant. |
| Recall@10 | Proportion of relevant movies successfully recommended. |
| Hit Rate@10 | Proportion of users receiving at least one relevant recommendation in their top 10. |
| RMSE | Measures rating prediction error. |
| MAE | Measures average absolute prediction error. |

### Hybrid Weight Comparison (Validation)

Five collaborative filtering (CF) and content-based (CB) weight combinations were evaluated using the validation dataset.

| CF Weight | CB Weight | Precision@10 | Recall@10 | Hit Rate@10 |
|---:|---:|---:|---:|---:|
| 100% | 0% | 0.0432 | 0.0323 | 0.2872 |
| 90% | 10% | 0.0568 | 0.0409 | 0.3818 |
| **70%** | **30%** | **0.0669** | **0.0538** | **0.3986** |
| 50% | 50% | 0.0645 | 0.0434 | 0.3682 |
| 30% | 70% | 0.0534 | 0.0383 | 0.3243 |

The 70:30 CF-to-CB configuration achieved the best validation performance among the tested configurations and was selected for final evaluation.

### Final Test Set Performance

The selected hybrid model was evaluated against the collaborative filtering baseline using a held-out test dataset.

**Evaluation configuration:**

- Evaluation users: 300
- Training ratings: 640,135
- Test ratings: 200,041
- Relevant test movies: 5,487
- Recommendation cutoff: Top 10
- Relevance threshold: Rating ≥ 4.0

| Metric | Collaborative Filtering | Hybrid (70:30) | Improvement |
|---|---:|---:|---:|
| Precision@10 | 0.0647 | **0.0783** | **21.13%** |
| Recall@10 | 0.0365 | **0.0501** | **37.19%** |
| Hit Rate@10 | 0.3633 | **0.4900** | **34.86%** |

### Key Results

The hybrid recommendation system outperformed the collaborative filtering baseline across all three ranking metrics.

- Precision@10 improved by 21.13%.
- Recall@10 improved by 37.19%.
- Hit Rate@10 improved by 34.86%.

The Hit Rate@10 increased from 36.33% to 49%, showing that the hybrid model was more successful at including at least one relevant movie in users' top 10 recommendations.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Matrix Factorization, TF-IDF |
| Recommendation Algorithms | Collaborative Filtering, Content-Based Filtering, Hybrid Filtering |
| Similarity Calculation | Cosine Similarity |
| Model Storage | Joblib |
| Frontend Application | Streamlit |
| Backend | FastAPI |
| Web Frontend | React, Vite |
| Movie Metadata and Posters | TMDB API |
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
│   └── src/
│
├── data/
│   ├── raw/
│   │   └── ml-1m/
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
│       ├── about.png
│       ├── home.png
│       ├── movie-explorer.png
│       ├── recommendations.png
│       └── similar-movies.png
│
├── models/
│   ├── collaborative_recommender_final.joblib
│   └── content_recommender.joblib
│
├── src/
│   ├── build_content_model.py
│   ├── compare_hybrid_weights.py
│   ├── evaluate_final_hybrid_model.py
│   ├── recommend_content.py
│   └── validate_hybrid_weights.py
│
├── streamlit_app.py
├── streamlit_recommender.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*Note: The project may contain additional supporting files and directories not shown above.*

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or compatible version.
- Git.
- A code editor such as Visual Studio Code.
- Internet connection for TMDB metadata and poster integration.

### 1. Clone the Repository

```bash
git clone https://github.com/varshakumari87/ScreenSync.git
```

### 2. Navigate to the Project Directory

```bash
cd ScreenSync
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a reference.

Add your own TMDB API credentials using the variable names specified in `.env.example`.

Do not upload your `.env` file or expose your API credentials on GitHub.

### 7. Run the Streamlit Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser, normally at:

```text
http://localhost:8501
```

---

## 🧪 Running Model Scripts

The following scripts support model development and evaluation.

### Build Content-Based Recommendation Model

```bash
python src/build_content_model.py
```

### Generate Content-Based Recommendations

```bash
python src/recommend_content.py
```

### Compare Hybrid Weight Configurations

```bash
python src/compare_hybrid_weights.py
```

### Validate Hybrid Weight Configurations

```bash
python src/validate_hybrid_weights.py
```

### Evaluate Final Hybrid Model

```bash
python src/evaluate_final_hybrid_model.py
```

The final evaluation results are saved to:

```text
data/processed/final_hybrid_evaluation.csv
```

---

## 🔮 Future Improvements

Potential future enhancements include:

- Deep learning-based recommendation models.
- Neural Collaborative Filtering.
- Improved movie metadata and feature engineering.
- User feedback and recommendation explanations.
- Real-time personalized recommendations.
- User authentication and personalized watchlists.
- Improved cold-start recommendations for new users and movies.
- Deployment as a scalable web application.

---

## 📚 References and Acknowledgements

- **MovieLens:** Movie rating dataset provided by GroupLens Research.
- **TMDB:** Movie metadata and poster information.
- **Python:** Programming language used for model development.
- **Streamlit:** Interactive application framework.
- **FastAPI:** Backend API framework.
- **React:** Frontend development library.

Movie and poster metadata are provided through TMDB.

This product uses the TMDB API but is not endorsed or certified by TMDB.

---

## 👩‍💻 Author

**Varsha Kumari**

GitHub: [varshakumari87](https://github.com/varshakumari87)

Project Repository: [ScreenSync](https://github.com/varshakumari87/ScreenSync)

---
