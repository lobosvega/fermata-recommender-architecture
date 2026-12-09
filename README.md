# FERMATA — Hybrid Music Recommender & Inference API

Python and FastAPI recommendation architecture combining item-item collaborative filtering, TF-IDF content similarity, and cold-start popularity fallbacks.

```mermaid
flowchart LR
    A[CSV / Synthetic] --> B[data_ingestion.py]
    B --> C[(processed/*.parquet)]
    C --> D[recommender_engine.py]
    D --> E[train_pipeline.py]
    E --> F[api/main.py]
```

## Quickstart
```bash
pip install -r requirements.txt
python -m src.train_pipeline
uvicorn src.api.main:app --port 8000
```

## v2 MLOps Roadmap
* **dbt:** Modular staging and feature-mart models
* **Orchestration:** Scheduled retraining and Precision@K drift checks
* **Terraform:** Cloud storage and container deployment IaC
