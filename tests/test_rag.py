"""Automated unit and API tests for Cloud RAG Studio."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.rag import RAGPipeline, chunk_text


class TestChunkingAndPipeline(unittest.TestCase):
    def test_chunk_text_splits_with_overlap(self) -> None:
        text = " ".join(f"word{i}" for i in range(120))
        chunks = chunk_text(text, chunk_size=120, overlap=20)
        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 120)

    def test_chunk_text_empty_returns_empty(self) -> None:
        self.assertEqual(chunk_text("   \n\t "), [])

    def test_rag_ingest_query_and_delete(self) -> None:
        rag = RAGPipeline(chunk_size=300, overlap=50)
        doc = rag.ingest_text(
            "FastAPI Guide",
            "FastAPI is a modern Python web framework for building APIs quickly. "
            "It uses Pydantic for request validation and Uvicorn as the ASGI server.",
        )
        self.assertEqual(doc.title, "FastAPI Guide")
        self.assertEqual(rag.store.chunk_count, 1)

        result = rag.query("What does FastAPI use for validation?", top_k=2)
        self.assertIn("Pydantic", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["mode"], "extractive-local")

        self.assertTrue(rag.delete_document(doc.doc_id))
        self.assertEqual(rag.store.chunk_count, 0)
        self.assertFalse(rag.delete_document("nonexistent"))

    def test_query_with_no_matching_terms_returns_graceful_message(self) -> None:
        rag = RAGPipeline()
        rag.ingest_text("Cooking", "Boil pasta in salted water for ten minutes.")
        res = rag.query("quantum entanglement superconductivity")
        self.assertEqual(res["sources"], [])
        self.assertIn("No matching context", res["answer"])

    def test_openai_mode_uses_mocked_http(self) -> None:
        rag = RAGPipeline()
        rag.ingest_text("Cloud", "Docker containers package applications reliably.")

        class FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "choices": [{"message": {"content": "Containers package apps [1]."}}]
                }

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False):
            with patch("app.rag.httpx.post", return_value=FakeResponse()) as mock_post:
                res = rag.query("What do containers do?")
                self.assertEqual(res["mode"], "openai-compatible")
                self.assertEqual(res["answer"], "Containers package apps [1].")
                mock_post.assert_called_once()


class TestFastAPIEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.client_cm = TestClient(app)
        self.client = self.client_cm.__enter__()

    def tearDown(self) -> None:
        self.client_cm.__exit__(None, None, None)

    def test_health_and_seeded_documents(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertGreaterEqual(body["documents"], 2)

    def test_ui_served(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Cloud RAG Studio", resp.text)

    def test_ingest_query_and_delete_flow(self) -> None:
        ingest = self.client.post(
            "/api/ingest",
            json={
                "title": "Dev.to Automation",
                "content": "GitHub Actions automates testing and deployment to cloud providers.",
            },
        )
        self.assertEqual(ingest.status_code, 200)
        doc_id = ingest.json()["doc_id"]

        query = self.client.post(
            "/api/query",
            json={"question": "What automates testing and deployment?", "top_k": 2},
        )
        self.assertEqual(query.status_code, 200)
        self.assertIn("GitHub Actions", query.json()["answer"])

        delete = self.client.delete(f"/api/documents/{doc_id}")
        self.assertEqual(delete.status_code, 200)


if __name__ == "__main__":
    unittest.main()
