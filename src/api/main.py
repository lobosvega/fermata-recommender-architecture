from pathlib import Path
import joblib
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from src.api.schemas import Req, Resp
from src.train_pipeline import MODEL_PATH, run_training_pipeline

app = FastAPI(title="Music Recommender & Visual Stream API")

m = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else run_training_pipeline()

_CATALOG_LOOKUP = (
    m.catalog_df.set_index("song_id")[["title", "artist_name", "release", "year"]]
    .to_dict(orient="index")
)


def _format_for_apple_music_and_td(raw_rec: dict) -> dict:
    """Flattens recommendation output with real artist/release/year from catalog_df."""
    items = raw_rec.get("recommendations", [])
    enriched_items = []
    for idx, item in enumerate(items, start=1):
        sid = item.get("song_id")
        meta = _CATALOG_LOOKUP.get(sid, {})
        year_val = meta.get("year")
        enriched_items.append({
            "rank": idx,
            "song_id": sid,
            "title": item.get("title") or meta.get("title"),
            "artist": meta.get("artist_name") or item.get("artist") or "Unknown Artist",
            "release": meta.get("release") or "Original Pressing",
            "year": int(year_val) if year_val and int(year_val) > 0 else None,
            "score": round(float(item.get("score", 0.0)), 4),
            "artwork_url": item.get("artwork_url"),
            "preview_url": item.get("preview_url"),
            "genre": item.get("genre"),
        })
    return {
        "user_id": raw_rec.get("user_id"),
        "count": len(enriched_items),
        "tracks": enriched_items,
    }


@app.get("/health")
def health():
    return {"status": "ok", "songs": len(m.catalog_df)}


@app.post("/recommendations", response_model=Resp)
def rec(p: Req):
    return m.recommend(p.user_id, p.top_k, p.alpha)


@app.post("/recommendations/enriched")
def rec_enriched(p: Req):
    raw = m.recommend(p.user_id, p.top_k, p.alpha)
    return _format_for_apple_music_and_td(raw)


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    TouchDesigner WebSocket DAT endpoint.
    Send JSON: {"user_id": "<id>", "top_k": 5, "alpha": 0.5}
    Receives flat JSON track metadata ready for visual mapping.
    """
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            user_id = payload.get("user_id")
            top_k = int(payload.get("top_k", 5))
            alpha = float(payload.get("alpha", 0.5))

            raw = m.recommend(user_id, top_k, alpha)
            formatted = _format_for_apple_music_and_td(raw)
            await websocket.send_json(formatted)
    except WebSocketDisconnect:
        pass


STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_listening_room() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")