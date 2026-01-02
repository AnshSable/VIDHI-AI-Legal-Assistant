# VIDHI - Phase 1: RAG Foundation

This phase focuses on the ingestion and retrieval of government legal documents using ChromaDB.

## Setup
1. Create a virtual environment: `python -m venv venv`
2. Activate: `.\venv\Scripts\activate` (Windows)
3. Install dependencies: `pip install -r requirements.txt`

## Components
- `data/raw/`: Place your PDF or TXT documents here.
- `backends/rag_service/ingest.py`: Script to process documents into ChromaDB.
- `backends/rag_service/query.py`: Script to test the retrieval quality.

## Usage
1. **Ingest**: Run `python backends/rag_service/ingest.py`
2. **Query**: Run `python backends/rag_service/query.py "How long is a learner's license valid?"`
