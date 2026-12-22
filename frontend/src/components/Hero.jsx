
import { motion } from "framer-motion";
import { Play, Info, Star } from "lucide-react";

function Hero({ movie }) {
  if (!movie) return null;

  return (
    <motion.section
      className="hero"
      initial={{ opacity: 0, y: 25 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.7 }}
      style={{
        backgroundImage: `
          linear-gradient(90deg, #09090f 5%, rgba(9,9,15,0.88) 35%, rgba(9,9,15,0.15) 100%),
          linear-gradient(0deg, #09090f 0%, transparent 45%),
          url(${movie.poster})
        `,
      }}
    >
      <div className="hero-content">
        <span className="hero-eyebrow">
          <Star size={15} fill="currentColor" />
          FEATURED MOVIE
        </span>

        <h1>{movie.title}</h1>

        <div className="hero-meta">
          <span>{movie.year}</span>
          <span className="meta-dot">•</span>
          <span>{movie.genre}</span>
          <span className="meta-dot">•</span>
          <span className="rating">
            <Star size={15} fill="currentColor" />
            {movie.rating}/10
          </span>
        </div>

        <p className="hero-description">{movie.description}</p>

        <div className="hero-actions">
          <button className="primary-button">
            <Play size={18} fill="currentColor" />
            Explore Movie
          </button>

          <button className="secondary-button">
            <Info size={18} />
            More Details
          </button>
        </div>
      </div>

      <div className="hero-label">YOUR NEXT FAVORITE FILM AWAITS</div>
    </motion.section>
  );
}

export default Hero;
