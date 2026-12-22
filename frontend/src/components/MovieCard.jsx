
import { motion } from "framer-motion";
import { Star, Play } from "lucide-react";

function MovieCard({ movie, index = 0, onSelect }) {
  return (
    <motion.article
      className="movie-card"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: index * 0.07 }}
      whileHover={{ y: -8, scale: 1.03 }}
      onClick={() => onSelect?.(movie)}
    >
      <div className="movie-poster-wrapper">
        <img
          src={movie.poster}
          alt={`${movie.title} poster`}
          className="movie-poster"
          loading="lazy"
        />

        <div className="movie-overlay">
          <div className="play-icon">
            <Play size={23} fill="currentColor" />
          </div>
          <span>View Details</span>
        </div>

        <div className="movie-rating">
          <Star size={13} fill="currentColor" />
          {movie.rating}
        </div>
      </div>

      <div className="movie-card-info">
        <h3>{movie.title}</h3>
        <div className="movie-card-meta">
          <span>{movie.year}</span>
          <span>•</span>
          <span>{movie.genre}</span>
        </div>
      </div>
    </motion.article>
  );
}

export default MovieCard;
