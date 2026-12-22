
import { Film, Home, Compass, Sparkles, Search } from "lucide-react";

function Navbar({ activePage, onNavigate, searchQuery, onSearch }) {
  const navItems = [
    { label: "Home", icon: Home },
    { label: "Discover", icon: Compass },
    { label: "For You", icon: Sparkles },
  ];

  return (
    <header className="navbar">
      <div className="navbar-brand" onClick={() => onNavigate("Home")}>
        <div className="brand-icon">
          <Film size={22} />
        </div>
        <span>Screen<span className="brand-highlight">Sync</span></span>
      </div>

      <nav className="navbar-links">
        {navItems.map((item) => {
          const Icon = item.icon;

          return (
            <button
              key={item.label}
              className={`nav-link ${
                activePage === item.label ? "active" : ""
              }`}
              onClick={() => onNavigate(item.label)}
            >
              <Icon size={17} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="navbar-search">
        <Search size={18} />
        <input
          type="text"
          placeholder="Search movies..."
          value={searchQuery}
          onChange={(event) => onSearch(event.target.value)}
        />
      </div>
    </header>
  );
}

export default Navbar;
