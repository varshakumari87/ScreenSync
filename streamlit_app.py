
import sys
from pathlib import Path

import streamlit as st


# =====================================================
# PROJECT CONFIGURATION
# =====================================================

ROOT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT_DIR / "src"))

from streamlit_recommender import ScreenSyncRecommender


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ScreenSync | AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(
        135deg,
        #0b1020 0%,
        #15152d 55%,
        #20132e 100%
    );
    color: #ffffff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.hero {
    padding: 38px;
    border-radius: 22px;
    background: linear-gradient(
        120deg,
        #34205e,
        #702f71,
        #263d70
    );
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 44px;
    font-weight: 800;
    margin-bottom: 5px;
    color: white;
}

.hero p {
    font-size: 16px;
    color: #e4d9ff;
}

.section-title {
    font-size: 26px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 18px;
    color: #ffffff;
}

.movie-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 15px;
    margin-bottom: 20px;
}

.score {
    color: #e5b7ff;
    font-weight: 700;
}

div[data-testid="stSidebar"] {
    background: #111329;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.07);
    padding: 15px;
    border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.08);
}

.stButton button {
    border-radius: 10px;
    border: none;
    background: linear-gradient(90deg, #9b5de5, #6c63ff);
    color: white;
    font-weight: 600;
    padding: 10px;
}

.stButton button:hover {
    border: none;
    color: white;
    background: linear-gradient(90deg, #b47af0, #8178ff);
}

img {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD RECOMMENDER
# =====================================================

@st.cache_resource
def load_recommender():
    return ScreenSyncRecommender()


try:
    recommender = load_recommender()

except Exception as error:
    st.error(f"Unable to load recommendation models: {error}")
    st.stop()


# =====================================================
# HELPER: DISPLAY MOVIE POSTER
# =====================================================

def display_poster(poster_url):

    if isinstance(poster_url, str) and poster_url.startswith("https://"):
        st.image(poster_url, use_container_width=True)

    else:
        st.markdown(
            """
            <div style="
                height: 250px;
                display: flex;
                align-items: center;
                justify-content: center;
                background: #24243e;
                border-radius: 12px;
                color: #aaa;
            ">
                Poster unavailable
            </div>
            """,
            unsafe_allow_html=True
        )


# =====================================================
# HELPER: RECOMMENDATION CARDS
# =====================================================

def display_recommendation_cards(data, columns_per_row=5):

    if data.empty:
        st.warning("No movies available.")
        return

    for start in range(0, len(data), columns_per_row):

        row_data = data.iloc[start:start + columns_per_row]

        columns = st.columns(columns_per_row)

        for column, (_, movie) in zip(columns, row_data.iterrows()):

            with column:

                display_poster(movie.get("poster_url"))

                st.markdown(
                    f"**{movie['title']}**"
                )

                st.caption(str(movie.get("genres", "")))

                if "predicted_rating" in movie.index:

                    st.markdown(
                        f"⭐ Predicted rating: "
                        f"**{movie['predicted_rating']:.2f}/5**"
                    )

                    st.markdown(
                        f"Hybrid score: "
                        f"**{movie['hybrid_score']:.4f}**"
                    )

                    st.caption(
                        f"CF: {movie['collaborative_score']:.4f} "
                        f"| CB: {movie['content_score']:.4f}"
                    )

                elif "similarity" in movie.index:

                    st.markdown(
                        f"Similarity: "
                        f"**{movie['similarity']:.4f}**"
                    )


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">

    <h1>🎬 ScreenSync</h1>

    <p>Your taste. Your movies. Your AI-powered recommendations.</p>

    <p>
        Discover movies you'll love with intelligent hybrid
        recommendation technology.
    </p>

</div>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🎥 ScreenSync")

st.sidebar.caption("AI Movie Discovery Platform")

page = st.sidebar.radio(
    "Explore",
    [
        "For You",
        "Find Similar Movies",
        "Movie Explorer",
        "About ScreenSync"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Recommendation Engine")

st.sidebar.markdown("""
- Collaborative Filtering
- Content-Based Filtering
- Hybrid Recommendation
""")

st.sidebar.caption("Hybrid weights: 70% CF + 30% CB")

st.sidebar.divider()

st.sidebar.caption("Powered by MovieLens and TMDB")


# =====================================================
# PAGE 1: PERSONALIZED RECOMMENDATIONS
# =====================================================

if page == "For You":

    st.markdown(
        '<div class="section-title">✨ Personalized For You</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Discover movies selected using your historical rating preferences."
    )

    col1, col2 = st.columns(2)

    with col1:

        user_id = st.number_input(
            "MovieLens User ID",
            min_value=1,
            max_value=6040,
            value=1,
            step=1
        )

    with col2:

        top_n = st.select_slider(
            "Number of recommendations",
            options=[5, 10, 15, 20],
            value=10
        )

    if st.button(
        "✨ Generate My Recommendations",
        use_container_width=True
    ):

        try:

            recommendations = recommender.recommend(
                int(user_id),
                int(top_n)
            )

            st.session_state["recommendations"] = recommendations
            st.session_state["active_user"] = int(user_id)
            st.session_state["active_top_n"] = int(top_n)

        except Exception as error:

            st.error(str(error))

    recommendations = st.session_state.get("recommendations")

    if recommendations is not None:

        if st.session_state.get("active_user") != int(user_id):

            st.info(
                "Click Generate My Recommendations to load this user's results."
            )

        elif st.session_state.get("active_top_n") != int(top_n):

            st.info(
                "Click Generate My Recommendations to update the number of results."
            )

        else:

            st.success(
                f"Recommendations generated for User {user_id}!"
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Movies Recommended",
                    len(recommendations)
                )

            with col2:
                st.metric(
                    "Average Predicted Rating",
                    f"{recommendations['predicted_rating'].mean():.2f}/5"
                )

            with col3:
                st.metric(
                    "Hybrid Model",
                    "70:30"
                )

            st.divider()

            st.subheader("Your Recommended Movies")

            display_recommendation_cards(
                recommendations,
                columns_per_row=5
            )


# =====================================================
# PAGE 2: FIND SIMILAR MOVIES
# =====================================================

elif page == "Find Similar Movies":

    st.markdown(
        '<div class="section-title">🎞️ Discover Similar Movies</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Choose a movie and discover other movies with similar content."
    )

    movie_options = recommender.movies.sort_values(
        "movielens_title"
    )

    selected_title = st.selectbox(
        "Choose a movie",
        movie_options["movielens_title"].tolist()
    )

    selected_movie = movie_options[
        movie_options["movielens_title"] == selected_title
    ].iloc[0]

    if st.button(
        "🔍 Find Similar Movies",
        use_container_width=True
    ):

        similar = recommender.get_similar_movies(
            int(selected_movie["movieId"]),
            10
        )

        st.session_state["similar_movies"] = similar
        st.session_state["similar_source"] = selected_title

    similar = st.session_state.get("similar_movies")

    if similar is not None:

        if st.session_state.get("similar_source") != selected_title:

            st.info(
                "Click Find Similar Movies to load results for this selection."
            )

        elif similar.empty:

            st.warning("No similar movies found.")

        else:

            st.success(
                f"Movies similar to {selected_title}"
            )

            st.caption(
                "Similarity scores represent cosine similarity, "
                "not recommendation probabilities."
            )

            display_recommendation_cards(
                similar,
                columns_per_row=5
            )


# =====================================================
# PAGE 3: MOVIE EXPLORER
# =====================================================

elif page == "Movie Explorer":

    st.markdown(
        '<div class="section-title">🎬 Movie Explorer</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Search the MovieLens movie collection."
    )

    search = st.text_input(
        "Search for a movie",
        placeholder="Enter a movie title..."
    )

    if search:

        results = recommender.all_movies[
            recommender.all_movies["title"].str.contains(
                search,
                case=False,
                na=False
            )
        ].head(30)

        if results.empty:

            st.warning("No matching movies found.")

        else:

            st.success(
                f"Found {len(results)} matching movies."
            )

            for start in range(0, len(results), 5):

                row_data = results.iloc[start:start + 5]

                columns = st.columns(5)

                for column, (_, movie) in zip(
                    columns,
                    row_data.iterrows()
                ):

                    with column:

                        movie_id = int(movie["movieId"])

                        poster_url = recommender.poster_lookup.get(
                            movie_id
                        )

                        display_poster(poster_url)

                        st.markdown(
                            f"**{movie['title']}**"
                        )

                        st.caption(str(movie["genres"]))

    else:

        st.info("Search for movies using their titles.")


# =====================================================
# PAGE 4: ABOUT SCREEN SYNC
# =====================================================

elif page == "About ScreenSync":

    st.markdown(
        '<div class="section-title">🧠 About ScreenSync</div>',
        unsafe_allow_html=True
    )

    st.write("""
    ScreenSync is an AI-powered hybrid movie recommendation system.

    It combines collaborative filtering and content-based filtering
    to generate personalized movie recommendations.

    The application uses historical user ratings and movie metadata
    to discover movies that users may enjoy.
    """)

    st.divider()

    st.subheader("How does it work?")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        ### Collaborative Filtering

        Learns user preferences from historical movie ratings.

        **Model:** Biased Matrix Factorization

        **Features:**
        - User preferences
        - Movie preferences
        - Latent factor representations
        - Predicted user ratings
        """)

    with col2:

        st.markdown("""
        ### Content-Based Filtering

        Finds similar movies using their metadata.

        **Model:** Custom TF-IDF and Cosine Similarity

        **Features:**
        - Genres
        - Keywords
        - Cast
        - Directors
        - Movie descriptions
        """)

    st.divider()

    st.subheader("Hybrid Recommendation")

    st.write(
        "ScreenSync combines both recommendation approaches "
        "using validation-selected weights."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Collaborative Filtering",
        "70%"
    )

    col2.metric(
        "Content-Based Filtering",
        "30%"
    )

    st.divider()

    st.subheader("Final Model Evaluation")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Precision@10",
        "9.80%"
    )

    col2.metric(
        "Recall@10",
        "6.02%"
    )

    col3.metric(
        "Hit Rate@10",
        "53.00%"
    )

    st.caption(
        "Evaluation on a reproducible sample of 300 users "
        "from the held-out test dataset. These metrics are "
        "offline evaluation results, not live user feedback."
    )

    st.divider()

    st.subheader("Dataset and Technology Stack")

    st.markdown("""
    **Datasets**
    - MovieLens 1M
    - TMDB 5000 Movies

    **Technology**
    - Python
    - NumPy
    - Pandas
    - Custom TF-IDF
    - Matrix Factorization
    - Cosine Similarity
    - Streamlit
    - TMDB API
    """)

    st.divider()

    st.caption(
        "This product uses the TMDB API but is not endorsed or certified by TMDB."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align: center;
        color: #aaa;
        padding: 15px;
    ">
        🎬 ScreenSync | AI-Powered Hybrid Movie Recommendation System
        <br>
        Built with Python, Machine Learning and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
