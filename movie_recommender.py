"""
Movie Recommendation System
============================
Implements two classic recommendation approaches so they can be compared:

  1. Content-Based Filtering
     -> Recommends movies similar to ones a user already liked, based on
        genre overlap (TF-IDF + cosine similarity on genre tags).

  2. Collaborative Filtering (user-based, via matrix factorization)
     -> Recommends movies liked by *other users* with similar rating
        patterns, using truncated SVD on the user-item ratings matrix.

USAGE:
  python movie_recommender.py --user_id 3 --method both --top_n 5

A small built-in sample dataset (movies + ratings) is used by default so this
runs immediately with no external files. To use your own data, pass
--movies_csv and --ratings_csv (see load_data() for expected columns).
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD


# ---------------------------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------------------------
def load_data(movies_csv: str = None, ratings_csv: str = None):
    """
    Loads movies (movie_id, title, genres) and ratings (user_id, movie_id, rating).
    Falls back to a small built-in sample dataset if no CSVs are given.
    """
    if movies_csv and ratings_csv:
        movies = pd.read_csv(movies_csv)
        ratings = pd.read_csv(ratings_csv)
        print(f"Loaded {len(movies)} movies and {len(ratings)} ratings from CSV.")
        return movies, ratings

    print("No CSVs provided — using built-in sample dataset.")
    movies = pd.DataFrame({
        "movie_id": range(1, 13),
        "title": [
            "The Dark Knight", "Inception", "Interstellar", "The Prestige",
            "Toy Story", "Finding Nemo", "Up",
            "The Notebook", "La La Land",
            "John Wick", "Mad Max: Fury Road",
            "The Grand Budapest Hotel",
        ],
        "genres": [
            "Action Crime Thriller", "Action SciFi Thriller", "SciFi Drama Adventure",
            "Drama Mystery Thriller", "Animation Family Comedy", "Animation Family Adventure",
            "Animation Family Adventure", "Romance Drama", "Romance Musical Drama",
            "Action Thriller Crime", "Action Adventure SciFi", "Comedy Drama",
        ],
    })

    # Simulated ratings: user_id, movie_id, rating (1-5)
    rng = np.random.default_rng(42)
    users = range(1, 8)
    rows = []
    for u in users:
        n_rated = rng.integers(4, 9)
        rated_movies = rng.choice(movies["movie_id"], size=n_rated, replace=False)
        for m in rated_movies:
            rows.append((u, m, rng.integers(1, 6)))
    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])

    print(f"Generated sample dataset: {len(movies)} movies, {len(users)} users, {len(ratings)} ratings.")
    return movies, ratings


# ---------------------------------------------------------------------------
# 2. CONTENT-BASED FILTERING
# ---------------------------------------------------------------------------
def content_based_recommend(movies: pd.DataFrame, ratings: pd.DataFrame,
                             user_id: int, top_n: int = 5) -> pd.DataFrame:
    """
    Recommends movies whose genres are most similar to the movies this user
    rated highly (rating >= 4).
    """
    tfidf = TfidfVectorizer()
    genre_matrix = tfidf.fit_transform(movies["genres"])
    similarity = cosine_similarity(genre_matrix)  # movie x movie similarity

    user_ratings = ratings[ratings["user_id"] == user_id]
    liked = user_ratings[user_ratings["rating"] >= 4]["movie_id"].tolist()

    if not liked:
        return pd.DataFrame(columns=["title", "genres", "score"])

    movie_idx = {mid: i for i, mid in enumerate(movies["movie_id"])}
    scores = np.zeros(len(movies))
    for mid in liked:
        scores += similarity[movie_idx[mid]]
    scores /= len(liked)

    already_rated = set(user_ratings["movie_id"])
    result = movies.copy()
    result["score"] = scores
    result = result[~result["movie_id"].isin(already_rated)]
    return result.sort_values("score", ascending=False).head(top_n)[["title", "genres", "score"]]


# ---------------------------------------------------------------------------
# 3. COLLABORATIVE FILTERING (matrix factorization)
# ---------------------------------------------------------------------------
def collaborative_recommend(movies: pd.DataFrame, ratings: pd.DataFrame,
                             user_id: int, top_n: int = 5, n_factors: int = 4) -> pd.DataFrame:
    """
    Builds a user-item ratings matrix, factorizes it with truncated SVD to
    learn latent taste dimensions, and predicts ratings for unrated movies.
    """
    user_item = ratings.pivot_table(index="user_id", columns="movie_id", values="rating").fillna(0)

    if user_id not in user_item.index:
        return pd.DataFrame(columns=["title", "genres", "predicted_rating"])

    n_factors = min(n_factors, min(user_item.shape) - 1)
    svd = TruncatedSVD(n_components=n_factors, random_state=42)
    user_factors = svd.fit_transform(user_item.values)
    item_factors = svd.components_

    predicted = user_factors @ item_factors  # reconstructed ratings matrix
    predicted_df = pd.DataFrame(predicted, index=user_item.index, columns=user_item.columns)

    user_row = predicted_df.loc[user_id]
    already_rated = set(ratings[ratings["user_id"] == user_id]["movie_id"])
    unrated = user_row[~user_row.index.isin(already_rated)].sort_values(ascending=False).head(top_n)

    result = movies[movies["movie_id"].isin(unrated.index)].copy()
    result["predicted_rating"] = result["movie_id"].map(unrated)
    return result.sort_values("predicted_rating", ascending=False)[["title", "genres", "predicted_rating"]]


# ---------------------------------------------------------------------------
# 4. MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Movie Recommendation System")
    parser.add_argument("--user_id", type=int, default=1, help="User ID to generate recommendations for")
    parser.add_argument("--top_n", type=int, default=5, help="Number of recommendations to return")
    parser.add_argument("--method", type=str, default="both",
                         choices=["content", "collaborative", "both"],
                         help="Which recommendation method to use")
    parser.add_argument("--movies_csv", type=str, default=None, help="Path to movies CSV (movie_id,title,genres)")
    parser.add_argument("--ratings_csv", type=str, default=None, help="Path to ratings CSV (user_id,movie_id,rating)")
    args = parser.parse_args()

    movies, ratings = load_data(args.movies_csv, args.ratings_csv)

    print(f"\nUser {args.user_id}'s existing ratings:")
    user_ratings = ratings[ratings["user_id"] == args.user_id].merge(movies, on="movie_id")
    print(user_ratings[["title", "genres", "rating"]].to_string(index=False))

    if args.method in ("content", "both"):
        print(f"\n--- Content-Based Recommendations (top {args.top_n}) ---")
        recs = content_based_recommend(movies, ratings, args.user_id, args.top_n)
        print(recs.to_string(index=False) if not recs.empty else "Not enough liked movies to base recommendations on.")

    if args.method in ("collaborative", "both"):
        print(f"\n--- Collaborative Filtering Recommendations (top {args.top_n}) ---")
        recs = collaborative_recommend(movies, ratings, args.user_id, args.top_n)
        print(recs.to_string(index=False) if not recs.empty else "Not enough data for this user.")


if __name__ == "__main__":
    main()
