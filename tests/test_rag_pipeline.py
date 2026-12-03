from unittest.mock import MagicMock


def test_vector_db_add_documents_uses_upsert():
    from app.services.vector_db import VectorDBManager

    manager = object.__new__(VectorDBManager)
    manager.embedding_service = MagicMock()
    manager.embedding_service.embed_texts.return_value = [[0.1, 0.2, 0.3]]
    manager.collection = MagicMock()

    manager.add_documents(
        [
            {
                "id": "doc_chunk_0",
                "content": "Enterprise RAG content",
                "metadata": {"source": "sample.txt"},
            }
        ]
    )

    manager.collection.upsert.assert_called_once_with(
        ids=["doc_chunk_0"],
        embeddings=[[0.1, 0.2, 0.3]],
        documents=["Enterprise RAG content"],
        metadatas=[{"source": "sample.txt"}],
    )
    manager.collection.add.assert_not_called()


def test_vector_db_search_empty_collection_returns_empty_results():
    from app.services.vector_db import VectorDBManager

    manager = object.__new__(VectorDBManager)
    manager.embedding_service = MagicMock()
    manager.collection = MagicMock()
    manager.collection.count.return_value = 0

    results = manager.search("anything")

    assert results == []
    manager.embedding_service.embed_query.assert_not_called()
    manager.collection.query.assert_not_called()


def test_rag_pipeline_rebuilds_hybrid_index_from_persisted_documents(monkeypatch):
    from app.pipeline import rag_pipeline

    persisted_docs = [
        {
            "id": "doc_chunk_0",
            "content": "Tesla builds electric vehicles.",
            "metadata": {"source": "Tesla.txt"},
        }
    ]

    vector_db = MagicMock()
    vector_db.get_all_documents.return_value = persisted_docs

    monkeypatch.setattr(rag_pipeline, "EmbeddingService", MagicMock())
    monkeypatch.setattr(rag_pipeline, "VectorDBManager", MagicMock(return_value=vector_db))
    monkeypatch.setattr(rag_pipeline, "DocumentLoader", MagicMock())
    monkeypatch.setattr(rag_pipeline, "Reranker", MagicMock())
    monkeypatch.setattr(rag_pipeline, "LLMService", MagicMock())
    hybrid_search = MagicMock()
    monkeypatch.setattr(rag_pipeline, "HybridSearchEngine", hybrid_search)

    pipeline = rag_pipeline.RAGPipeline(use_reranking=False, use_hybrid_search=True)

    hybrid_search.assert_called_once_with(persisted_docs)
    assert pipeline.hybrid_search == hybrid_search.return_value


def test_format_context_label_uses_source_and_chunk_id():
    from app.pipeline.rag_pipeline import RAGPipeline

    label = RAGPipeline._format_context_label({"source": "Tesla.txt", "chunk_id": 2})

    assert label == "[source: Tesla.txt; chunk: 2]"


def test_format_context_label_includes_page_number_when_available():
    from app.pipeline.rag_pipeline import RAGPipeline

    label = RAGPipeline._format_context_label(
        {"source": "Report.pdf", "page_number": 4, "chunk_id": 2}
    )

    assert label == "[source: Report.pdf; page: 4; chunk: 2]"


def test_prepare_context_uses_source_chunk_labels():
    from app.pipeline.rag_pipeline import RAGPipeline

    pipeline = object.__new__(RAGPipeline)
    context = pipeline._prepare_context(
        [
            {
                "content": "Tesla builds electric vehicles.",
                "metadata": {"source": "Tesla.txt", "chunk_id": 2},
            }
        ]
    )

    assert "[source: Tesla.txt; chunk: 2]" in context
    assert "Tesla builds electric vehicles." in context


def test_query_does_not_require_mlflow_when_disabled(monkeypatch):
    from app.pipeline import rag_pipeline


    pipeline = object.__new__(rag_pipeline.RAGPipeline)
    pipeline.use_reranking = True
    pipeline.use_hybrid_search = True
    pipeline.retrieve = MagicMock(
        return_value=[
            {
                "id": "doc_chunk_0",
                "content": "Tesla builds electric vehicles.",
                "metadata": {"source": "Tesla.txt", "chunk_id": 0},
                "rerank_score": 0.9,
            }
        ]
    )
    pipeline.generate = MagicMock(return_value="Tesla builds electric vehicles.")
    monkeypatch.setattr(rag_pipeline.settings, "ENABLE_MLFLOW", False)
    monkeypatch.setattr(rag_pipeline, "init_mlflow", MagicMock(side_effect=RuntimeError("down")))

    result = pipeline.query("What does Tesla build?", k=3)

    assert result["answer"] == "Tesla builds electric vehicles."
    rag_pipeline.init_mlflow.assert_not_called()


def test_query_continues_when_enabled_mlflow_logging_fails(monkeypatch):
    from app.pipeline import rag_pipeline

    pipeline = object.__new__(rag_pipeline.RAGPipeline)
    pipeline.use_reranking = True
    pipeline.use_hybrid_search = True
    pipeline.retrieve = MagicMock(return_value=[])
    pipeline.generate = MagicMock(return_value="No context answer.")
    monkeypatch.setattr(rag_pipeline.settings, "ENABLE_MLFLOW", True)
    monkeypatch.setattr(rag_pipeline, "init_mlflow", MagicMock(side_effect=RuntimeError("down")))

    result = pipeline.query("Anything?", k=3)

    assert result["answer"] == "No context answer."
    rag_pipeline.init_mlflow.assert_called_once()