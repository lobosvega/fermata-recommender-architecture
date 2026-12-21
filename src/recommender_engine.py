from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _normalize(x: np.ndarray) -> np.ndarray:
    """Min-max normalize a 1D score array to [0, 1]."""
    span = np.ptp(x)
    if span < 1e-9:
        return np.zeros_like(x, dtype=float)
    return (x - x.min()) / span


def _bpm_similarity_vec(bpms: np.ndarray, target_bpm: float, sigma: float = 12.0) -> np.ndarray:
    """0..1 tempo similarity allowing for half-time / double-time feel."""
    valid = (bpms > 0) & np.isfinite(bpms)
    out = np.zeros_like(bpms, dtype=float)
    if not target_bpm or target_bpm <= 0 or not valid.any():
        return out
    b = bpms[valid]
    diff = np.minimum.reduce([
        np.abs(b - target_bpm),
        np.abs(b - 2.0 * target_bpm),
        np.abs(2.0 * b - target_bpm),
    ])
    out[valid] = np.exp(-((diff / sigma) ** 2))
    return out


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
            (
                self.interactions_df["play_count"].astype(float).values,
                (self.interactions_df["u_row"].values, self.interactions_df["song_idx"].values),
            ),
            shape=(len(self.user_to_idx), len(self.catalog_df)),
        )
        self.collab_sim = cosine_similarity(self.user_item_matrix.T)
        np.fill_diagonal(self.collab_sim, 0.0)
        corpus = (
            self.catalog_df["title"].fillna("")
            + " "
            + self.catalog_df["artist_name"].fillna("")
            + " "
            + self.catalog_df["release"].fillna("")
        )
        self.content_sim = cosine_similarity(TfidfVectorizer(stop_words="english").fit_transform(corpus))
        np.fill_diagonal(self.content_sim, 0.0)
        raw = np.asarray(self.user_item_matrix.sum(axis=0)).ravel()
        self.pop_scores = raw / (raw.max() if raw.max() > 0 else 1.0)
        return self

    def recommend(
        self,
        user_id: Optional[str] = None,
        top_k: int = 5,
        alpha: Optional[float] = None,
        target_bpm: Optional[float] = None,
        bpm_weight: float = 0.0,
    ) -> Dict:
        a = self.default_alpha if alpha is None else float(alpha)
        bw = float(np.clip(bpm_weight, 0.0, 1.0))

        if user_id in self.user_to_idx:
            u_raw = self.user_item_matrix[self.user_to_idx[user_id]].toarray().ravel()
            # Dampen extreme replay counts so one song doesn't dominate
            u_w = np.log1p(u_raw)
            history = set(u_raw.nonzero()[0])
            c_raw = u_w @ self.collab_sim
            t_raw = u_w @ self.content_sim
            strategy = "hybrid_user"
        else:
            history = set()
            c_raw = self.pop_scores
            t_raw = self.pop_scores
            strategy = "cold_start"

        base_score = a * _normalize(c_raw) + (1.0 - a) * _normalize(t_raw)

        # Optional BPM blend (only active if catalog_df has a 'bpm' column and target_bpm is set)
        if bw > 0.0 and target_bpm and "bpm" in self.catalog_df.columns:
            bpm_vals = self.catalog_df["bpm"].fillna(0.0).to_numpy(dtype=float)
            bpm_sim = _bpm_similarity_vec(bpm_vals, float(target_bpm))
            hyb = (1.0 - bw) * base_score + bw * bpm_sim
            strategy = f"{strategy}+bpm"
        else:
            hyb = base_score

        idx = [i for i in np.argsort(-hyb) if i not in history][:top_k]
        recs: List[Dict] = []
        for rank, i in enumerate(idx, 1):
            row = self.catalog_df.iloc[i]
            item = {
                "rank": rank,
                "song_id": row["song_id"],
                "title": row["title"],
                "score": round(float(hyb[i]), 4),
            }
            if "bpm" in self.catalog_df.columns and pd.notna(row["bpm"]):
                item["bpm"] = round(float(row["bpm"]), 1)
            recs.append(item)

        return {"user_id": user_id, "strategy": strategy, "recommendations": recs}