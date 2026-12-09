from pathlib import Path
import joblib
from src.data_ingestion import load_and_clean_data
from src.recommender_engine import HybridMusicRecommender
MODEL_PATH = Path("models/fermata_hybrid_model.joblib")
def run_training_pipeline(alpha=0.65):
    m = HybridMusicRecommender(alpha).fit(*load_and_clean_data())
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(m, MODEL_PATH)
    print("SAVED:", MODEL_PATH, MODEL_PATH.stat().st_size, "bytes")
    return m
if __name__ == "__main__": run_training_pipeline()
