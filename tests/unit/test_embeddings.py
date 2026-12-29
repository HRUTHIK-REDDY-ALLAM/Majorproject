"""Tests for text embeddings being optional: evidence is ingested and found
with or without the sentence-transformers package."""

from __future__ import annotations

from datetime import datetime

import pytest

from detective_ai.ingestion import embeddings
from detective_ai.ingestion.log_processor import process_access_logs
from detective_ai.ingestion.statement_processor import process_statement
from detective_ai.storage.case_context import CaseEvidence


@pytest.fixture
def model(monkeypatch):
    """Stands in for the embedding model. `model.fail` makes it raise."""

    class Model:
        fail: Exception | None = None
        calls = 0

        def __call__(self, texts):
            Model.calls += 1
            if Model.fail is not None:
                raise Model.fail
            return [[0.25] * 384 for _ in texts]

    stand_in = Model()
    monkeypatch.setattr(embeddings, "embed_texts", stand_in)
    monkeypatch.setattr(embeddings, "_retry_at", 0.0)
    return Model


class TestOptionalEmbeddings:
    def test_vectors_when_the_model_is_there(self, model):
        assert embeddings.try_embed_text("a red jacket") == [0.25] * 384
        assert len(embeddings.try_embed_texts(["a", "b", "c"])) == 3
        assert embeddings.try_embed_texts([]) == []

    def test_none_when_the_package_is_not_installed_and_no_second_attempt(self, model):
        model.fail = ImportError("No module named 'sentence_transformers'")
        assert embeddings.try_embed_text("a red jacket") is None
        assert embeddings.try_embed_texts(["a", "b"]) is None
        assert model.calls == 1  # it is not going to be installed while running

    def test_a_model_that_cannot_be_loaded_is_tried_again_later(self, model, monkeypatch):
        model.fail = OSError("could not download the model")
        assert embeddings.try_embed_text("a red jacket") is None
        assert embeddings.try_embed_text("a blue coat") is None
        assert model.calls == 1  # not on every piece of evidence
        model.fail = None
        monkeypatch.setattr(embeddings, "_retry_at", 0.0)  # the wait is over
        assert embeddings.try_embed_text("a blue coat") == [0.25] * 384


class TestIngestionWithoutEmbeddings:
    LOGS = (
        '[{"person_id": "EMP001", "person_name": "John Smith", "location": "Main Entrance",'
        ' "timestamp": "2025-01-15T08:05:00", "action": "entry"}]'
    )

    def test_logs_and_statements_are_stored_all_the_same(self, database, model):
        model.fail = ImportError("No module named 'sentence_transformers'")
        entries = process_access_logs(content=self.LOGS, format="json",
                                      source="badge_system", case_id="c1")
        statement = process_statement(
            text="I saw John arrive just after eight.", source="Receptionist",
            statement_time=datetime(2025, 1, 15, 12, 0),
            event_time=datetime(2025, 1, 15, 8, 5), reliability_score=0.8, case_id="c1",
        )
        assert len(entries) == 1 and statement.id
        with database.session() as session:
            evidence = CaseEvidence.load(session, "c1")
            assert list(evidence.items) == ["L1", "W1"]
            assert all(row.embedding is None for row in evidence.rows)
            # And it can still be found: by its words.
            context = evidence.question_context("when did John Smith enter?")
            assert "[L1 2025-01-15 08:05:00] John Smith (EMP001): entry at Main Entrance" \
                in context.text

    def test_with_the_model_the_evidence_carries_its_embedding(self, database, model):
        process_access_logs(content=self.LOGS, format="json", source="badge_system",
                            case_id="c2")
        with database.session() as session:
            rows = CaseEvidence.load(session, "c2").rows
            assert [len(row.embedding) for row in rows] == [384]
