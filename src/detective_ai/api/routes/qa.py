"""Q&A API routes: answer questions about the evidence of a case."""

from __future__ import annotations

import logging

from fastapi import APIRouter

from detective_ai.api.schemas import QARequest, StatusResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/qa", tags=["Q&A"])


@router.post("/{case_id}", response_model=StatusResponse)
def ask_question(case_id: str, request: QARequest):
    """Ask a natural-language question about a case.

    Works as soon as evidence has been ingested; an investigation does not
    have to have been run. The evidence relevant to the question is
    retrieved and a reasoning model answers from it; if the answer is a
    visible detail that the stored description does not state, the frames
    of that moment are looked at again with the question.

    A plain `def` so FastAPI runs it in a worker thread: the database
    reads, the embedding and the model calls are all blocking.
    """
    from detective_ai.qa import QuestionError, answer_question

    try:
        result = answer_question(case_id, request.question, request.history)
    except QuestionError as e:
        return StatusResponse(status="error", message=str(e))
    except Exception as e:
        logger.exception(f"Q&A failed for case {case_id}")
        return StatusResponse(status="error", message=f"Failed to answer question: {e}")
    return StatusResponse(
        status="success",
        message="Question answered",
        data={**result, "case_id": case_id},
    )
