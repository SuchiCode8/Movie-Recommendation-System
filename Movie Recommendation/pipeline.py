"""
Movie Recommendation System — Content-Based Filtering
End-to-end pipeline: load -> preprocess -> feature engineer -> model -> evaluate -> recommend
"""

import ast
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

pd.set_option("display.max_colwidth", 60)

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
def load_data(path="data/movies.csv"):
    df = pd.read_csv(path)
    for col in ["genres", "keywords", "cast", "crew"]:
        df[col] = df[col].apply(ast.literal_eval)
    return df

# ---------------------------------------------------------------
# 2. DATA PREPROCESSING
# ---------------------------------------------------------------
STOPWORDS = set("""a an the and or but if while is are was were be been being
to of in on at by for with about against between into through during before
after above below from up down out off over under again further this that
these those it its as not no""".split())

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(tokens)

def preprocess(df):
    df = df.copy()
    # handle missing values
    df["overview"] = df["overview"].fillna("")
    df["genres"] = df["genres"].apply(lambda x: x if isinstance(x, list) else [])
    df["keywords"] = df["keywords"].apply(lambda x: x if isinstance(x, list) else [])
    df["cast"] = df["cast"].apply(lambda x: x if isinstance(x, list) else [])
    df["crew"] = df["crew"].apply(lambda x: x if isinstance(x, list) else [])

    # combine features into a single text "tag" per movie
    def join_tokens(lst):
        return " ".join(str(t).replace(" ", "") for t in lst)

    df["combined_text"] = (
        join_tokens(df["genres"].iloc[0]) if False else ""
    )  # placeholder, real build below row-wise

    df["soup"] = df.apply(
        lambda r: " ".join([
            join_tokens(r["genres"]),
            join_tokens(r["keywords"]),
            join_tokens(r["cast"][:3]),
            join_tokens(r["crew"]),
            r["overview"],
        ]),
        axis=1,
    )
    df["soup"] = df["soup"].apply(clean_text)
    return df

# ---------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------------
def engineer_features(df):
    df = df.copy()
    df["genre_count"] = df["genres"].apply(len)
    df["keyword_count"] = df["keywords"].apply(len)
    df["cast_count"] = df["cast"].apply(len)
    df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    df["release_year"] = df["release_year"].fillna(df["release_year"].median())

    # TF-IDF text vectorization on the combined "soup"
    tfidf = TfidfVectorizer(max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df["soup"])

    # normalize numeric/count features
    numeric_cols = ["genre_count", "keyword_count", "cast_count",
                     "release_year", "popularity", "vote_average"]
    scaler = MinMaxScaler()
    numeric_scaled = scaler.fit_transform(df[numeric_cols])

    # final feature matrix = [numeric features | TF-IDF features]
    # numeric block is down-weighted so it acts as a tie-breaker / secondary
    # signal rather than overwhelming the much higher-dimensional, sparser
    # TF-IDF content signal (which is what should drive "similar movie" matches)
    NUMERIC_WEIGHT = 0.15
    from scipy.sparse import hstack, csr_matrix
    final_features = hstack([
        csr_matrix(numeric_scaled * NUMERIC_WEIGHT),
        tfidf_matrix
    ]).tocsr()

    return df, final_features, tfidf, scaler

# ---------------------------------------------------------------
# 4. MODEL BUILDING
# ---------------------------------------------------------------
def build_similarity_model(final_features):
    """Cosine similarity matrix over the full feature set."""
    sim_matrix = cosine_similarity(final_features)
    return sim_matrix

def build_knn_model(final_features, n_neighbors=11):
    knn = NearestNeighbors(metric="cosine", algorithm="brute")
    knn.fit(final_features)
    return knn

# ---------------------------------------------------------------
# 5. RECOMMENDATION
# ---------------------------------------------------------------
def recommend(title, df, sim_matrix, top_n=5):
    matches = df.index[df["title"].str.lower() == title.lower()]
    if len(matches) == 0:
        close = df[df["title"].str.contains(title, case=False, na=False)]
        if close.empty:
            raise ValueError(f"'{title}' not found in dataset.")
        idx = close.index[0]
    else:
        idx = matches[0]

    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]

    rec_idx = [i for i, _ in scores]
    rec_scores = [round(s, 3) for _, s in scores]

    result = df.loc[rec_idx, ["title", "genres"]].copy()
    result.insert(0, "rank", range(1, len(result) + 1))
    result["similarity_score"] = rec_scores
    return result.reset_index(drop=True)

# ---------------------------------------------------------------
# 6. EVALUATION (Precision@K / Recall@K using genre-overlap as relevance proxy)
# ---------------------------------------------------------------
def is_relevant(row_genres, query_genres, threshold=1):
    return len(set(row_genres) & set(query_genres)) >= threshold

def evaluate_model(df, sim_matrix, k_list=(5, 10, 20)):
    results = {k: {"precision": [], "recall": []} for k in k_list}

    for idx in range(len(df)):
        query_genres = set(df.loc[idx, "genres"])
        if not query_genres:
            continue
        scores = list(enumerate(sim_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx]

        # ground-truth relevant set: all other movies sharing >=1 genre
        relevant_set = {
            i for i in range(len(df))
            if i != idx and is_relevant(df.loc[i, "genres"], query_genres)
        }
        if not relevant_set:
            continue

        for k in k_list:
            top_k = [i for i, _ in scores[:k]]
            hits = len(set(top_k) & relevant_set)
            precision = hits / k
            recall = hits / len(relevant_set)
            results[k]["precision"].append(precision)
            results[k]["recall"].append(recall)

    summary = []
    for k in k_list:
        p = np.mean(results[k]["precision"]) if results[k]["precision"] else 0
        r = np.mean(results[k]["recall"]) if results[k]["recall"] else 0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0
        summary.append({"k": k, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)})
    return pd.DataFrame(summary)

# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("1) Loading data...")
    df = load_data("data/movies.csv")
    print(f"   {len(df)} movies loaded.")

    print("2) Preprocessing...")
    df = preprocess(df)

    print("3) Feature engineering...")
    df, final_features, tfidf, scaler = engineer_features(df)
    print(f"   Feature matrix shape: {final_features.shape}")

    print("4) Building similarity model (cosine similarity)...")
    sim_matrix = build_similarity_model(final_features)

    print("5) Evaluating model (genre-overlap relevance proxy)...")
    eval_df = evaluate_model(df, sim_matrix)
    print(eval_df.to_string(index=False))

    print("\n6) Sample recommendations for 'Interstellar':")
    print(recommend("Interstellar", df, sim_matrix, top_n=5).to_string(index=False))

    print("\n6b) Sample recommendations for 'The Dark Knight':")
    print(recommend("The Dark Knight", df, sim_matrix, top_n=5).to_string(index=False))

    print("\n6c) Sample recommendations for 'Toy Story':")
    print(recommend("Toy Story", df, sim_matrix, top_n=5).to_string(index=False))
