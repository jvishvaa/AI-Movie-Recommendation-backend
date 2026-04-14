from fastapi import FastAPI
import requests
import os
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------
# Setup
# --------------------
load_dotenv()

app = FastAPI()
model = SentenceTransformer("all-MiniLM-L6-v2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TMDB_API_KEY = os.getenv("TMDB_API_KEY")

# --------------------
# Genre Mapping (IMPORTANT)
# --------------------
GENRE_MAP = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    18: "Drama",
    10751: "Family",
    14: "Fantasy",
    36: "History",
    27: "Horror",
    10402: "Music",
    9648: "Mystery",
    10749: "Romance",
    878: "Science Fiction",
    10770: "TV Movie",
    53: "Thriller",
    10752: "War",
    37: "Western"
}

# --------------------
# Helper: Convert movie to AI-readable text
# --------------------
def movie_to_text(movie: dict) -> str:
    overview = movie.get("overview", "")

    # Handle BOTH movie formats
    if "genres" in movie:
        genre_names = [g["name"] for g in movie.get("genres", [])]
    else:
        genre_names = [
            GENRE_MAP[g] for g in movie.get("genre_ids", [])
            if g in GENRE_MAP
        ]

    genres = " ".join(genre_names)

    return f"{overview}. Genres: {genres}"

# --------------------
# Fetch popular movies (comparison pool)
# --------------------
def fetch_popular_movies(pages: int = 3):
    movies = []

    for page in range(1, pages + 1):
        response = requests.get(
            "https://api.themoviedb.org/3/movie/popular",
            params={
                "api_key": TMDB_API_KEY,
                "page": page
            }
        )
        movies.extend(response.json().get("results", []))

    return movies

# --------------------
# Routes
# --------------------
@app.get("/")
def home():
    return {"message": "Backend is running!"}

# 🔍 Search movie (used to get movie ID)
@app.get("/search")
def search_movie(query: str):
    if not TMDB_API_KEY:
        return {"error": "TMDB_API_KEY is not set in .env" }

    try:
        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params={
                "api_key": TMDB_API_KEY,
                "query": query
            }
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}

# 🎯 Recommend similar movies (SEMANTIC)
@app.get("/recommend")
def recommend(movie_id: int):
    try:
        # 1. Fetch target movie details
        target_movie = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}",
            params={"api_key": TMDB_API_KEY}
        ).json()

        target_text = movie_to_text(target_movie)

        if not target_text.strip():
            return {"error": "Target movie has no usable content"}

        # 2. Fetch comparison pool
        movie_pool = fetch_popular_movies(pages=3)

        # Remove the target movie itself
        movie_pool = [m for m in movie_pool if m["id"] != movie_id]

        # 3. Convert pool movies to text
        pool_texts = [movie_to_text(m) for m in movie_pool]

        # 4. Create embeddings
        target_vector = model.encode([target_text])
        pool_vectors = model.encode(pool_texts)

        # 5. Compute similarity
        similarities = cosine_similarity(target_vector, pool_vectors)[0]

        # 6. Rank movies
        ranked_movies = sorted(
            zip(similarities, movie_pool),
            key=lambda x: x[0],
            reverse=True
        )

        # 7. Return top 10 recommendations
        recommendations = [movie for _, movie in ranked_movies[:10]]

        return recommendations

    except Exception as e:
        return {"error": str(e)}
