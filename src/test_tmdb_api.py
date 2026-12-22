
import os
import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("TMDB_API_READ_ACCESS_TOKEN")

if not TOKEN:
    raise ValueError("TMDB API token not found. Check your .env file.")

url = "https://api.themoviedb.org/3/movie/862"

headers = {
    "accept": "application/json",
    "Authorization": f"Bearer {TOKEN}"
}

response = requests.get(url, headers=headers, timeout=20)

print("HTTP Status:", response.status_code)

if response.status_code == 200:
    movie = response.json()

    print("TMDB API connected successfully!")
    print("Movie:", movie.get("title"))
    print("Poster path:", movie.get("poster_path"))

    poster_path = movie.get("poster_path")

    if poster_path:
        print(
            "Poster URL:",
            f"https://image.tmdb.org/t/p/w500{poster_path}"
        )
else:
    print("API request failed:")
    print(response.text)
