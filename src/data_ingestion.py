from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

RAW_DIR, OUT_DIR = Path("Data"), Path("Data/processed")


def generate_synthetic(seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    songs = [
        ("S001", "Nocturne in Blue", "Aether Ensemble", "Midnight", 2022),
        ("S002", "Glass Horizon", "Aether Ensemble", "Midnight", 2022),
        ("S003", "Velvet Static", "Kora Vance", "Analog Dreams", 2021),
        ("S004", "Copper Rain", "Kora Vance", "Analog Dreams", 2021),
        ("S005", "Subway Reverie", "Metro Quartet", "City Lights", 2020),
        ("S006", "5AM Express", "Metro Quartet", "City Lights", 2020),
    ]
    songs += [
        ("S007", "Solaris Drift", "Nadia Lin", "Orbital", 2023),
        ("S008", "Eventide", "Nadia Lin", "Orbital", 2023),
        ("S009", "Monolith", "Brutalist Sound", "Concrete", 2019),
        ("S010", "Gridlines", "Brutalist Sound", "Concrete", 2019),
        ("S011", "Saffron Tea", "Harbor Trio", "Botanica", 2024),
        ("S012", "Cedar Wind", "Harbor Trio", "Botanica", 2024),
    ]
    song_df = pd.DataFrame(songs, columns=["song_id", "title", "artist_name", "release", "year"])
    clusters = {"U001": ["S001", "S002", "S007", "S008"], "U002": ["S001", "S002", "S011", "S012"], "U003": ["S003", "S004", "S007", "S008"], "U004": ["S003", "S004", "S009", "S010"], "U005": ["S005", "S006", "S011", "S012"], "U006": ["S005", "S006", "S001", "S009"]}
    rows = [{"user_id": u, "song_id": s, "play_count": int(rng.integers(3, 18))} for u, sl in clusters.items() for s in sl]
    return pd.DataFrame(rows), song_df


def load_and_clean_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    c_path, s_path = RAW_DIR / "count_data.csv", RAW_DIR / "song_data.csv"
    if c_path.exists() and s_path.exists():
        count_df, song_df, mode = pd.read_csv(c_path), pd.read_csv(s_path), "raw_csv"
    else:
        count_df, song_df = generate_synthetic()
        mode = "synthetic_sample"
    count_df = count_df.drop(columns=["Unnamed: 0"], errors="ignore").dropna(subset=["user_id", "song_id", "play_count"])
    song_df = song_df.drop(columns=["Unnamed: 0"], errors="ignore").dropna(subset=["song_id"]).drop_duplicates("song_id")
    count_df["user_id"], count_df["song_id"] = count_df["user_id"].astype(str).str.strip(), count_df["song_id"].astype(str).str.strip()
    song_df["song_id"] = song_df["song_id"].astype(str).str.strip()
    for col in ["title", "artist_name", "release"]:
        song_df[col] = song_df[col].fillna("Unknown").astype(str).str.strip() if col in song_df.columns else "Unknown"
    song_df["year"] = pd.to_numeric(song_df.get("year", 0), errors="coerce").fillna(0).astype(int)
    merged = pd.merge(count_df, song_df, on="song_id", how="inner")
    catalog = song_df[song_df["song_id"].isin(merged["song_id"].unique())].reset_index(drop=True)
    u_enc, s_enc = LabelEncoder(), LabelEncoder()
    catalog["song_idx"] = s_enc.fit_transform(catalog["song_id"])
    merged["user_idx"], merged["song_idx"] = u_enc.fit_transform(merged["user_id"]), s_enc.transform(merged["song_id"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(OUT_DIR / "interactions.parquet", index=False)
    catalog.to_parquet(OUT_DIR / "catalog.parquet", index=False)
    print(f"[Ingestion:{mode}] Users={merged['user_id'].nunique()} | Songs={len(catalog)} | Rows={len(merged)}")
    return merged, catalog
