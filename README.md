# Movie Recommendation System

A simple movie recommender built with `scikit-learn`, implementing and comparing two classic approaches:

- **Content-Based Filtering** — recommends movies similar in genre to ones a user rated highly (TF-IDF + cosine similarity)
- **Collaborative Filtering** — recommends movies liked by users with similar rating patterns, using matrix factorization (Truncated SVD) on the user-item ratings matrix

## Features

- Runs immediately with a small built-in sample dataset (12 movies, 7 users) — no external files needed
- Supports your own data via CSV (e.g. the [MovieLens dataset](https://grouplens.org/datasets/movielens/))
- Prints side-by-side recommendations from both methods so you can compare how they differ

## Installation

```bash
git clone https://github.com/Manvendra205/Movie-Recommendation-System.git
cd Movie-Recommendation-System
pip install -r requirements.txt
```

## Usage

```bash
python movie_recommender.py --user_id 1 --method both --top_n 5
```

**Arguments:**

| Flag             | Default | Description                                                  |
|------------------|---------|----------------------------------------------------------------|
| `--user_id`      | `1`     | User ID to generate recommendations for                        |
| `--top_n`        | `5`     | Number of recommendations to return                            |
| `--method`       | `both`  | `content`, `collaborative`, or `both`                           |
| `--movies_csv`   | `None`  | Path to your own movies CSV (`movie_id, title, genres`)         |
| `--ratings_csv`  | `None`  | Path to your own ratings CSV (`user_id, movie_id, rating`)      |

## How It Works

1. **Content-based:** builds a TF-IDF vector from each movie's genre tags, then computes cosine similarity between all movies. For a given user, it averages similarity scores across movies they rated 4+ stars, and ranks unrated movies by that score.
2. **Collaborative filtering:** builds a user × movie ratings matrix, factorizes it with Truncated SVD to learn latent "taste dimensions," then reconstructs predicted ratings for movies the user hasn't seen yet.

## Example Output

```
User 1's existing ratings:
       title                     genres  rating
   Toy Story    Animation Family Comedy       2
   John Wick      Action Thriller Crime       1
          Up Animation Family Adventure       3
Finding Nemo Animation Family Adventure       5

--- Content-Based Recommendations (top 5) ---
             title                 genres    score
      Interstellar  SciFi Drama Adventure 0.306160
Mad Max: Fury Road Action Adventure SciFi 0.297646

--- Collaborative Filtering Recommendations (top 5) ---
                   title                 genres  predicted_rating
               Inception  Action SciFi Thriller          1.072418
The Grand Budapest Hotel           Comedy Drama          0.519625
```

Note how the two methods disagree — content-based filtering only looks at genre overlap, while collaborative filtering learns from rating *patterns* across users, ignoring genre entirely.

## Limitations & Notes

- **Cold start problem:** collaborative filtering can't recommend anything for a brand-new user with no ratings — content-based filtering fills that gap.
- Real-world systems (e.g. Netflix) typically combine both approaches into a **hybrid recommender** for better results.
- The built-in dataset is tiny and synthetic, meant for demonstrating the pipeline — swap in MovieLens or a larger dataset for more meaningful results.

## Possible Extensions

- Add a hybrid model that blends both scores
- Use real MovieLens data (100K or 1M ratings)
- Try neighborhood-based (k-NN) collaborative filtering instead of SVD
- Incorporate movie metadata (cast, director, year) into content-based features

## License

MIT
