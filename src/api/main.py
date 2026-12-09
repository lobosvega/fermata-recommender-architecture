import joblib
from fastapi import FastAPI
from src.api.schemas import Req, Resp
from src.train_pipeline import MODEL_PATH, run_training_pipeline
app = FastAPI(title="FERMATA API")
m = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else run_training_pipeline()
@app.get("/health")
def health(): return {"status": "ok", "songs": len(m.catalog_df)}
@app.post("/recommendations", response_model=Resp)
def rec(p: Req): return m.recommend(p.user_id, p.top_k, p.alpha)
