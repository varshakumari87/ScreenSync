
import { useMemo, useState } from "react";

import Navbar from "./components/Navbar";
import Hero from "./components/Hero";
import MovieSection from "./components/MovieSection";

import { featuredMovie, movies } from "./data/movies";

import "./App.css";

function App() {
  const [activePage, setActivePage] = useState("Home");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedMovie, setSelectedMovie] = useState(null);

  const filteredMovies = useMemo(() => {
    return movies.filter((movie) =>
      movie.title.toLowerCase().includes(searchQuery.toLowerCase())
    );
  }, [searchQuery]);

  const displayedMovies = searchQuery ? filteredMovies : movies;

  return (
    <div className="app">
      <Navbar
        activePage={activePage}
        onNavigate={setActivePage}
        searchQuery={searchQuery}
        onSearch={setSearchQuery}
      />

      <main className="main-content">
        {!searchQuery && activePage === "Home" && (
          <Hero movie={featuredMovie} />
        )}

        <MovieSection
          title={
            searchQuery
              ? "Search Results"
              : activePage === "For You"
                ? "Recommended For You"
                : activePage === "Discover"
                  ? "Discover Movies"
                  : "Trending Movies"
          }
          subtitle={
            searchQuery
              ? `Results for "${searchQuery}"`
              : "Explore movies and discover your next favourite."
          }
          movies={displayedMovies}
          onSelect={setSelectedMovie}
        />

        <footer className="app-footer">
          <p>
            ScreenSync — Discover movies you'll love.
          </p>
          <p>
            This product uses the TMDB API but is not endorsed or
            certified by TMDB.
          </p>
        </footer>
      </main>

      {selectedMovie && (
        <div
          className="movie-modal-backdrop"
          onClick={() => setSelectedMovie(null)}
        >
          <div
            className="movie-modal"
            onClick={(event) => event.stopPropagation()}
          >
            <button
              className="modal-close"
              onClick={() => setSelectedMovie(null)}
            >
              ×
            </button>

            <img
              src={selectedMovie.poster}
              alt={selectedMovie.title}
            />

            <div>
              <h2>{selectedMovie.title}</h2>
              <p>
                {selectedMovie.year} · {selectedMovie.genre}
              </p>
              <p>⭐ {selectedMovie.rating}/10</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
