# This program has been developed by students from the bachelor Computer Science at Utrecht
# University within the Software Project course.
# © Copyright Utrecht University (Department of Information and Computing Sciences)

import asyncio
import json
import logging
from typing import Annotated

from fastapi import Depends
from fastapi.responses import StreamingResponse

from app.dependencies import ConnectionsRepoDep, PublicationsRepoDep
from app.prompts import (
    SYSTEM_PROMPT,
    get_labels,
    get_summary_system_prompt,
)
from app.schemas.ai import EntityRef
from app.schemas.connections import (
    DEFAULT_ORGANIZATIONS_SORT,
    DEFAULT_PEOPLE_SORT,
    PUBLICATION_YEAR_DEDUP_FALLBACK,
    PUBLICATION_YEAR_MISSING_FALLBACK_DESC,
)
from app.services.ai import AIService, build_llm_payload
from app.services.interfaces import AbstractPipelineService
from app.utils.budget import data_budget, fit_publications, fit_ranked_lines, tokens
from app.utils.formatters import clean_name, format_organizations, format_publications
from app.utils.streaming import iter_sse_payloads

log = logging.getLogger(__name__)

# AIServiceDep is defined here rather than in dependencies.py because moving it there
# would create a circular import: dependencies.py → services/ai.py → dependencies.py.
AIServiceDep = Annotated[AIService, Depends()]
SUMMARY_MAX_TOKENS = 300


# Assembles the full system prompt sent to the LLM: base rules + entity context + data sections.
# Sections are joined with double newlines so the LLM sees clean paragraph breaks between blocks.
# None/empty sections are filtered out so the LLM never sees blank headings with no content.
def _build(entity: EntityRef, *sections: str) -> str:
    return "\n\n".join([SYSTEM_PROMPT, entity.context_text(), *filter(None, sections)])


# Formats fitted publication strings as numbered Document blocks that the LLM can cite by index.
# The numbering matches the citation format in SYSTEM_PROMPT: (Source: [1]), (Source: [2]), etc.
def _pub_blocks(fitted: list[str]) -> str:
    return "\n\n".join(f"Document [{i + 1}]\n{block}" for i, block in enumerate(fitted))


# Splits a publication into (core_text, abstract_text) so the budget fitter can strip
# abstracts before dropping whole entries when the context window is tight.
# Fields are omitted entirely when None/empty rather than emitting "Title: None" noise.
def _pub_entry(
    doi: str,
    title: str | None,
    year: int | None,
    category: str | None,
    abstract: str,
) -> tuple[str, str]:
    return (
        "\n".join(
            filter(
                None,
                [
                    f"DOI: {doi}",
                    f"Title: {title}" if title else None,
                    f"Year: {year}" if year else None,
                    f"Category: {category}" if category else None,
                ],
            )
        ),
        f"Abstract: {abstract}" if abstract else "",
    )


# The graph deduplication logic picks the newest DOI as the representative, but abstracts are
# stored on individual DOI nodes. A representative may lack an abstract while one of its merged
# versions has one, so we check all version DOIs before giving up.
def _find_abstract(pub, abstracts: dict[str, str]) -> str:
    if pub.doi in abstracts:
        return abstracts[pub.doi]
    for v in pub.versions or []:
        if v.get("doi") in abstracts:
            return abstracts[v["doi"]]
    return ""


class PipelineService(AbstractPipelineService):
    def __init__(
        self,
        repo: ConnectionsRepoDep,
        publications: PublicationsRepoDep,
        ai: AIServiceDep,
    ):
        self.repo = repo
        self.publications = publications
        self.ai = ai

    # asyncio.gather runs both repo calls concurrently to minimise latency. Each call uses
    # asyncio.to_thread because the Neo4j driver is synchronous — to_thread offloads the
    # blocking call to a thread pool so it does not stall the async event loop.

    # Fetches affiliations and top collaborators for a person entity.
    # These form the "graph context" section of the executive summary prompt —
    # structured data about who the person works with, separate from their publications.
    async def _person_graph_sections(self, entity_id: str, language: str) -> list[str]:
        affiliations_rows, collabs = await asyncio.gather(
            asyncio.to_thread(
                self.repo.get_person_organizations,
                entity_id,
                sort=DEFAULT_ORGANIZATIONS_SORT,
                limit=10,
                cursor_name=None,
                cursor_org_id=None,
            ),
            asyncio.to_thread(
                self.repo.get_person_collaborators_ranked,
                entity_id,
                limit=20,
            ),
        )
        labels = get_labels(language)
        sections = []
        if affiliations_rows:
            affiliations = format_organizations(affiliations_rows)
            sections.append(
                labels.section_affiliations + "\n" + "\n".join(f"  - {org.name}" for org in affiliations if org.name)
            )
        if collabs:
            sections.append(
                labels.section_top_collaborators
                + "\n"
                + "\n".join(f"  - {clean_name(r['rawName'])} ({r['sharedPubs']} shared publications)" for r in collabs)
            )
        return sections

    # Fetches members and related organisations for an organisation entity.
    # Equivalent to _person_graph_sections but for the organisation graph context.
    async def _org_graph_sections(self, entity_id: str, language: str) -> list[str]:
        members_rows, orgs = await asyncio.gather(
            asyncio.to_thread(
                self.repo.get_org_members,
                entity_id,
                sort=DEFAULT_PEOPLE_SORT,
                limit=20,
                cursor_name=None,
                cursor_author_id=None,
            ),
            asyncio.to_thread(
                self.repo.get_org_related_orgs_ranked,
                entity_id,
                limit=20,
            ),
        )
        labels = get_labels(language)
        sections = []
        if members_rows:
            sections.append(
                labels.section_members
                + "\n"
                + "\n".join(f"  - {clean_name(r.get('rawName'))}" for r in members_rows if r.get("rawName"))
            )
        if orgs:
            sections.append(
                labels.section_related_orgs
                + "\n"
                + "\n".join(f"  - {r['name']} ({r['sharedMembers']} shared members)" for r in orgs)
            )
        return sections

    async def executive_summary_context(self, entity: EntityRef, prompt: str, language: str = "en") -> str:
        """Vector search + graph sections; token budget is split between the two."""
        graph_fetch = (
            self._person_graph_sections(entity.id, language) if entity.type == "person" else self._org_graph_sections(entity.id, language)
        )
        # Run the vector search and graph fetch concurrently — they are independent.
        similar_docs, graph_sections = await asyncio.gather(
            self.ai.get_similar_publications(prompt, entity, top_k=10),
            graph_fetch,
        )
        graph_text = "\n\n".join(graph_sections)
        # Reserve tokens for the graph text first, then give the remainder to publications.
        # This ensures the structured graph context always fits, and publications fill what's left.
        pubs_budget = max(0, data_budget(entity, prompt) - tokens(graph_text))
        pubs_data = [
            _pub_entry(
                pub["doi"],
                pub.get("title"),
                pub.get("year"),
                pub.get("category"),
                pub.get("abstract") or "",
            )
            for pub in similar_docs
        ]
        fitted = fit_publications(pubs_data, pubs_budget)
        labels = get_labels(language)
        return _build(
            entity,
            graph_text,
            _pub_blocks(fitted) if fitted else labels.fallback_no_abstracts,
        )

    async def cv_context(self, entity: EntityRef, prompt: str, language: str = "en") -> str:
        """CV uses the same retrieval context as the executive summary."""
        return await self.executive_summary_context(entity, prompt, language)

    async def layman_summary_context(self, entity: EntityRef, prompt: str, language: str = "en") -> str:
        """Layman summary uses the same retrieval context as the executive summary."""
        return await self.executive_summary_context(entity, prompt, language)

    async def top_organizations_context(self, entity: EntityRef, prompt: str, language: str = "en") -> str:
        """Graph only — orgs ranked by shared publications (person) or shared members (org)."""
        budget = data_budget(entity, prompt)
        labels = get_labels(language)
        if entity.type == "person":
            # For a person: organisations they have co-published with, ranked by shared pub count.
            orgs = await asyncio.to_thread(
                self.repo.get_person_collab_organizations,
                entity.id,
                limit=50,
            )
            fitted = fit_ranked_lines(
                [f"{i + 1}. {r['name']} ({r['sharedPubs']} shared publications)" for i, r in enumerate(orgs)],
                budget,
            )
            section = labels.section_collab_orgs_ranked + "\n" + "\n".join(fitted) if fitted else labels.fallback_no_collab_orgs
        else:
            # For an organisation: other organisations that share members, ranked by shared member count.
            orgs = await asyncio.to_thread(
                self.repo.get_org_related_orgs_ranked,
                entity.id,
                limit=50,
            )
            fitted = fit_ranked_lines(
                [f"{i + 1}. {r['name']} ({r['sharedMembers']} shared members)" for i, r in enumerate(orgs)],
                budget,
            )
            section = labels.section_related_orgs_ranked + "\n" + "\n".join(fitted) if fitted else labels.fallback_no_related_orgs
        return _build(entity, section)

    async def top_collaborators_context(self, entity: EntityRef, prompt: str, language: str = "en") -> str:
        """Graph only — co-authors ranked by shared pubs (person) or external collaborators (org)."""
        budget = data_budget(entity, prompt)
        labels = get_labels(language)
        if entity.type == "person":
            # Co-authors ranked by the number of publications they share with this person.
            collabs = await asyncio.to_thread(
                self.repo.get_person_collaborators_ranked,
                entity.id,
                limit=50,
            )
            fitted = fit_ranked_lines(
                [
                    f"{i + 1}. {clean_name(r['rawName'])} ({r['sharedPubs']} shared publications)"
                    for i, r in enumerate(collabs)
                ],
                budget,
            )
            section = labels.section_collaborators_ranked + "\n" + "\n".join(fitted) if fitted else labels.fallback_no_collaborators
        else:
            # External collaborators: people who co-authored with org members but are not
            # themselves members of the organisation, ranked by shared publication count.
            collabs = await asyncio.to_thread(
                self.repo.get_org_external_collaborators_ranked,
                entity.id,
                limit=50,
            )
            fitted = fit_ranked_lines(
                [
                    f"{i + 1}. {clean_name(r['rawName'])} ({r['sharedPubs']} shared publications)"
                    for i, r in enumerate(collabs)
                ],
                budget,
            )
            section = (
                labels.section_external_collabs_ranked + "\n" + "\n".join(fitted) if fitted else labels.fallback_no_external_collabs
            )
        return _build(entity, section)

    async def recent_publications_context(self, entity: EntityRef, prompt: str, language: str = "en") -> str:
        """Graph sorted by year DESC + abstract lookup by DOI."""
        # No cursor — fetch from the top of the year_desc sort with a generous limit.
        # The budget fitter will trim the list to fit the context window.
        _pub_kwargs = dict(
            sort="year_desc",
            limit=50,
            dedup_year_fallback=PUBLICATION_YEAR_DEDUP_FALLBACK,
            year_fallback=PUBLICATION_YEAR_MISSING_FALLBACK_DESC,
            year_from=None,
            year_to=None,
            cursor_has_year=None,
            cursor_year=None,
            cursor_key=None,
            cursor_doi=None,
        )
        pub_method = self.repo.get_person_publications if entity.type == "person" else self.repo.get_org_publications
        raw_rows = await asyncio.to_thread(pub_method, entity.id, **_pub_kwargs)
        publications = format_publications(raw_rows)

        # Collect all DOIs including version DOIs so the abstract lookup has the widest
        # possible chance of finding an abstract for each representative publication.
        all_dois = [pub.doi for pub in publications]
        for pub in publications:
            if pub.versions:
                all_dois.extend(v["doi"] for v in pub.versions if v.get("doi"))
        abstracts = await asyncio.to_thread(self.publications.find_abstracts_by_doi, all_dois)

        pubs_data = [
            _pub_entry(pub.doi, pub.title, pub.year, pub.category, _find_abstract(pub, abstracts))
            for pub in publications
        ]
        fitted = fit_publications(pubs_data, data_budget(entity, prompt))
        labels = get_labels(language)
        return _build(entity, _pub_blocks(fitted) if fitted else labels.fallback_no_publications)

    def stream(self, system_prompt: str, user_prompt: str) -> StreamingResponse:
        return self.ai.streaming_chat(build_llm_payload(system_prompt, user_prompt))

    def stream_two_phase(
        self,
        system_prompt: str,
        user_prompt: str,
        language: str = "en",
    ) -> StreamingResponse:
        """Stream the full answer first, then a short language-matched summary."""

        async def generate():
            full_tokens: list[str] = []

            full_stream = self.stream(system_prompt, user_prompt)
            async for payload in iter_sse_payloads(full_stream):
                if payload == "[DONE]":
                    break
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                if data.get("error"):
                    yield f"data: {json.dumps(data)}\n\n"
                    yield "data: [DONE]\n\n"
                    return

                token = data.get("token")
                if token:
                    full_tokens.append(token)
                    yield f"data: {json.dumps({'token': token})}\n\n"

            yield f"data: {json.dumps({'phase_change': True})}\n\n"

            summary_stream = self.ai.streaming_chat(
                build_llm_payload(
                    get_summary_system_prompt(language),
                    "".join(full_tokens),
                    num_predict=SUMMARY_MAX_TOKENS,
                )
            )
            async for payload in iter_sse_payloads(summary_stream):
                if payload == "[DONE]":
                    break
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                if data.get("error"):
                    yield f"data: {json.dumps(data)}\n\n"
                    yield "data: [DONE]\n\n"
                    return

                token = data.get("token")
                if token:
                    yield f"data: {json.dumps({'token': token})}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
