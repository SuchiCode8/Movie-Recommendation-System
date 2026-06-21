# Movie Recommendation System — Project 1 (Innovexa Catalyst, Batch 2026)

A content-based movie recommendation engine built with the pipeline described in
the project brief: Data Collection → Preprocessing → Feature Engineering →
Model Building → Evaluation → Recommendations.

## Files

| File | Description |
|---|---|
| `Movie_Recommendation_System.ipynb` | **Main deliverable.** Fully executed Jupyter notebook — open it and every cell already shows its output (no need to re-run, though you can). |
| `pipeline.py` | Same logic as a plain `.py` script, runnable from the command line: `python pipeline.py` |
| `data/movies.csv` | Sample dataset — 50 well-known movies in the same schema as TMDB 5000 (`movie_id, title, genres, keywords, cast, crew, overview, release_date, popularity, vote_average, vote_count`). |
| `data/make_dataset.py` | Script that generated `movies.csv`. |
| `evaluation_plot.png` | Precision/Recall/F1 vs K chart, also embedded in the notebook. |
| `movie_recommender.pkl` | Saved trained pipeline (TF-IDF vectorizer, scaler, similarity matrix) — load this directly in an app without retraining. |

## Why a 50-movie sample instead of the full 5,000?

This environment has no internet access, so the real **TMDB 5000 Movie Dataset**
couldn't be downloaded from Kaggle. Everything else in the brief — preprocessing,
feature engineering, TF-IDF, cosine similarity, KNN, evaluation metrics — is
implemented exactly as scoped and runs end-to-end on the sample data.

**To scale up to the real dataset (no code changes needed beyond the loader):**
1. Download `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` from
   https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
2. Merge them on `movie_id` and reshape into the same 11-column schema used in
   `data/movies.csv` (the credits file's `cast`/`crew` are JSON strings — parse
   with `ast.literal_eval` or `json.loads`, same as this notebook already does).
3. Save the result as `data/movies.csv`.
4. Re-run the notebook from Section 1 — the rest of the pipeline is unchanged.

## How the recommender works

1. All text fields (genres, keywords, top-3 cast, director, overview) are merged
   into one "soup" per movie and cleaned (lowercased, stopwords removed).
2. The soup is vectorized with **TF-IDF**.
3. Numeric metadata (genre/keyword/cast counts, release year, popularity, vote
   average) is min-max scaled and concatenated as a down-weighted secondary
   signal, so content similarity still drives the recommendation.
4. **Cosine similarity** is computed over the combined feature matrix; a **KNN**
   model is also fit for fast top-N lookup on larger datasets.
5. `recommend("Movie Title")` returns the top-N most similar movies.

## Evaluation approach

With no logged user-click data available, relevance is approximated using
genre overlap (a recommended movie counts as "relevant" if it shares ≥1 genre
with the query movie) — a standard proxy for content-based recommenders.
Precision@K / Recall@K / F1@K are reported for K = 5, 10, 20.

## Tech stack

Python · Pandas · NumPy · Scikit-learn (TF-IDF, cosine similarity, KNN,
MinMaxScaler) · SciPy (sparse matrices) · Matplotlib
