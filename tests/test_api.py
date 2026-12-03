import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
"""FastAPI smoke tests using TestClient with a mocked RAG pipeline."""


#Fixtures

@pytest.fixture()
def mock_pipeline():
    """A minimal mock that satisfies all route calls."""
    p = MagicMock()
    p.get_stats.return_value = {
        "vector_db": {"collection_name": "enterprise_docs", "document_count": 10},
        "use_reranking": True,
        "use_hybrid_search": True,
    }
    p.retrieve.return_value = [
        {
            "id": "doc_chunk_0",
            "content": "Tesla is an energy company.",
            "metadata": {"source": "Tesla.txt", "page_number": 4, "chunk_id": 0},
            "rerank_score": 0.9,
        }
    ]
    p._format_context_label.side_effect = lambda metadata: (
        f"[source: {metadata.get('source', 'Unknown')}; "
        f"page: {metadata['page_number']}; "
        f"chunk: {metadata.get('chunk_id', 'unknown')}]"
    )
    p._prepare_context.return_value = "Tesla is an energy company."
    p.query.return_value = {
        "query": "What is Tesla?",
        "answer": "Tesla is an energy and automotive company.",
        "sources": [
            {
                "id": "doc_chunk_0",
                "source": "Tesla.txt",
                "page_number": 4,
                "chunk_id": 0,
                "context_label": "[source: Tesla.txt; page: 4; chunk: 0]",
                "relevance_score": 0.9,
            }
        ],
    }
    return p


@pytest.fixture()
def client(mock_pipeline):
    """TestClient with pipeline injected into app.state."""
    from app.api.main import app
    
    # Override app lifespan to prevent real pipeline creation during tests
    from contextlib import asynccontextmanager
    @asynccontextmanager
    async def mock_lifespan(app):
        app.state.rag_pipeline = mock_pipeline
        yield
        
    app.router.lifespan_context = mock_lifespan
    
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


#Health 

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "healthy"


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "endpoints" in r.json()


#Admin 

def test_stats(client):
    r = client.get("/stats")
    assert r.status_code == 200
    assert r.json()["status"] == "success"


def test_initialize(client, mock_pipeline):
    r = client.post("/initialize", json={"force_reload": False})
    assert r.status_code == 200
    mock_pipeline.initialize_database.assert_called_once()


#Query
def test_query_empty_string_errors(client):
    r = client.post("/query", json={"query": "   "})
    assert r.status_code == 400


def test_query_success(client, mock_pipeline):
    r = client.post("/query", json={"query": "What is Tesla?", "k": 3})
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
    assert data["query"] == "What is Tesla?"
    assert data["sources"][0]["page_number"] == 4
    assert data["sources"][0]["chunk_id"] == 0
    assert data["sources"][0]["context_label"] == "[source: Tesla.txt; page: 4; chunk: 0]"
    mock_pipeline.query.assert_called_once_with(
        "What is Tesla?",
        k=3,
        history=None,
        use_reranking=True,
    )


def test_retrieve_success(client, mock_pipeline):
    r = client.post("/retrieve", json={"query": "Tesla mission", "k": 3})
    assert r.status_code == 200
    data = r.json()
    assert data["total_results"] >= 1
    assert data["results"][0]["page_number"] == 4
    assert data["results"][0]["chunk_id"] == 0
    assert data["results"][0]["context_label"] == "[source: Tesla.txt; page: 4; chunk: 0]"
    mock_pipeline.retrieve.assert_called_once_with("Tesla mission", k=3, use_reranking=True)


def test_query_can_disable_reranking(client, mock_pipeline):
    r = client.post("/query", json={"query": "What is Tesla?", "k": 3, "use_reranking": False})
    assert r.status_code == 200
    mock_pipeline.query.assert_called_once_with(
        "What is Tesla?",
        k=3,
        history=None,
        use_reranking=False,
    )
