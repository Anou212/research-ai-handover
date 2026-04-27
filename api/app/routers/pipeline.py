# This program has been developed by students from the bachelor Computer Science at Utrecht
# University within the Software Project course.
# © Copyright Utrecht University (Department of Information and Computing Sciences)

"""Streaming SSE endpoint for the prompt pipelines."""

import logging
from typing import Annotated, Callable

from fastapi import APIRouter, Depends, HTTPException

from app.prompts import get_pipeline_prompt
from app.schemas.ai import PipelineRequest
from app.services.pipeline import PipelineService

log = logging.getLogger(__name__)
router = APIRouter()

PipelineServiceDep = Annotated[PipelineService, Depends()]

# Each entry maps pipeline type → unbound PipelineService method.
#
# Storing unbound method references rather than method name strings means a typo or a
# missing method raises an AttributeError at import time rather than silently passing
# validation and crashing on the first real request.
#
# To add a new pipeline: add one entry here, one method on PipelineService, and
# NL/EN prompt strings in prompts.py.
_PIPELINES: dict[str, Callable] = {
    "executiveSummary": PipelineService.executive_summary_context,
    "laymanSummary": PipelineService.layman_summary_context,
    "cv": PipelineService.cv_context,
    "topOrganizations": PipelineService.top_organizations_context,
    "topCollaborators": PipelineService.top_collaborators_context,
    "recentPublications": PipelineService.recent_publications_context,
}

@router.post("/pipeline/{prompt_type}")
async def pipeline(prompt_type: str, req: PipelineRequest, service: PipelineServiceDep):
    """Build prompt context and return a streaming two-phase pipeline response.

    Raises:
        HTTPException: With 404 for unknown pipeline types, 400 for invalid entity/pipeline
            combinations, and 503 when context retrieval fails.
    """
    if prompt_type not in _PIPELINES:
        raise HTTPException(status_code=404, detail=f"Unknown pipeline: {prompt_type}")
    if prompt_type == "cv" and req.entity.type != "person":
        raise HTTPException(
            status_code=400,
            detail="CV pipeline is only available for person entities",
        )

    prompt = get_pipeline_prompt(prompt_type, req.language)
    context_fn = _PIPELINES[prompt_type]

    # context_fn fetches graph data and builds the full system prompt string.
    # This is separated from service.stream_two_phase so errors during retrieval return 503
    # rather than silently producing a broken stream.
    # Called via getattr so that dependency-overridden mocks in tests receive the call
    # on their own method rather than having the unbound function invoked with self=mock.
    try:
        system_prompt = await getattr(service, context_fn.__name__)(
            req.entity,
            prompt,
            req.language,
        )
    except Exception:
        log.exception("Pipeline retrieval failed for %s", prompt_type)
        raise HTTPException(status_code=503, detail="Pipeline retrieval failed")

    # stream_two_phase returns a StreamingResponse immediately; FastAPI drives the async generator.
    # The prompt text doubles as both the user-facing query and the retrieval seed used
    # when building the context — it is intentionally the same string for both.
    return service.stream_two_phase(system_prompt, prompt, req.language)
