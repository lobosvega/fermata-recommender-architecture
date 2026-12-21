from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class HybridMusicRecommender:
    def __init__(self, default_alpha: float = 0.65):
        self.default_alpha = default_alpha
        self.catalog_df: Optional[pd.DataFrame] = None
        self.interactions_df: Optional[pd.DataFrame] = None
        self.user_item_matrix: Optional[csr_matrix] = None
        self.collab_sim: Optional[np.ndarray] = None
        self.content_sim: Optional[np.ndarray] = None
        self.pop_scores: Optional[np.ndarray] = None
        self.user_to_idx: Dict[str, int] = {}
        self.song_to_idx: Dict[str, int] = {}

    def fit(self, interactions_df: pd.DataFrame, catalog_df: pd.DataFrame) -> "HybridMusicRecommender":
        self.interactions_df = interactions_df.copy()
        self.catalog_df = catalog_df.sort_values("song_idx").reset_index(drop=True)
        self.song_to_idx = dict(zip(self.catalog_df["song_id"], self.catalog_df["song_idx"]))
        self.user_to_idx = {u: i for i, u in enumerate(sorted(self.interactions_df["user_id"].unique()))}
        self.interactions_df["u_row"] = self.interactions_df["user_id"].map(self.user_to_idx)
        self.user_item_matrix = csr_matrix(
            (self.interactions_df["play_count"].astype(float).values, (self.interactions_df["u_row"].values, self.interactions_df["song_idx"].values)),
            shape=(len(self.user_to_idx), len(self.catalog_df)),
        )
        self.collab_sim = cosine_similarity(self.user_item_matrix.T)
        np.fill_diagonal(self.collab_sim, 0.0)
        corpus = self.catalog_df["title"] + " " + self.catalog_df["artist_name"] + " " + self.catalog_df["release"]
        self.content_sim = cosine_similarity(TfidfVectorizer(stop_words="english").fit_transform(corpus))
        np.fill_diagonal(self.content_sim, 0.0)
        raw = np.asarray(self.user_item_matrix.sum(axis=0)).ravel()
        self.pop_scores = raw / (raw.max() if raw.max() > 0 else 1.0)
        return self
    def recommend(self, user_id=None, top_k=5, alpha=None):
        a = self.default_alpha if alpha is None else alpha
        if user_id in self.user_to_idx:
            u = self.user_item_matrix[self.user_to_idx[user_id]].toarray().ravel()
            h, c, t, st = set(u.nonzero()[0]), u @ self.collab_sim, u @ self.content_sim, "hybrid_user"
        else:
            h, c, t, st = set(), self.pop_scores, self.pop_scores, "cold_start"
        n = lambda x: (x - x.min())/(np.ptp(x) or 1)
        hyb = a * n(c) + (1 - a) * n(t)
        idx = [i for i in np.argsort(-hyb) if i not in h][:top_k]
        return {"user_id": user_id, "strategy": st, "recommendations": [{"rank": k, **self.catalog_df.iloc[i][["song_id", "title"]].to_dict(), "score": round(float(hyb[i]), 4)} for k, i in enumerate(idx, 1)]}
