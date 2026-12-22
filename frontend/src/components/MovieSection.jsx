
import { Film } from "lucide-react";
import MovieCard from "./MovieCard";

function MovieSection({ title, subtitle, movies, onSelect }) {
  return (
    <section className="movie-section">
      <div className="section-heading">
        <div>
          <div className="section-title-row">
            <Film size={21} />
            <h2>{title}</h2>
          </div>
          {subtitle && <p>{subtitle}</p>}
        </div>

        <span className="movie-count">
          {movies.length} {movies.length === 1 ? "movie" : "movies"}
        </span>
      </div>

      {movies.length > 0 ? (
        <div className="movie-grid">
          {movies.map((movie, index) => (
            <MovieCard
              key={movie.id}
              movie={movie}
              index={index}
              onSelect={onSelect}
            />
          ))}
        </div>
      ) : (
        <div className="empty-state">
          <Film size={32} />
          <h3>No movies found</h3>
          <p>Try another search to discover more movies.</p>
        </div>
      )}
    </section>
  );
}

export default MovieSection;
