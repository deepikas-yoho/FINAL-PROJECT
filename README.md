# Enterprise AI Customer Intelligence & Operations (core version)

## Run (Windows PowerShell)
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    copy .env.example .env      # then add your keys
    python -m app.train
    python -m pytest
    uvicorn app.main:app --reload
Open http://127.0.0.1:8000. Put your documents (PDF/TXT/CSV) in data/docs and restart.

## Still to add for the full assessment
API data enrichment and cleaning/joins, revenue regression, XGBoost and model comparison,
K-Means, DistilBERT and PyTorch, NER/sentiment/intent, Word documents, Qdrant/pgvector,
PostgreSQL, reranker, HyDE, query rewriting, long-term memory, RAGAS, 50+ documents,
exploratory notebook and Transformer brief.
