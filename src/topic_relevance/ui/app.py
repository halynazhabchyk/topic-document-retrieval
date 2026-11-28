"""Streamlit-сторінка для демонстрації алгоритму на захисті (інтерфейс англійською)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from topic_relevance.application.search_service import SearchService
from topic_relevance.application.upload_service import UploadReport
from topic_relevance.core.config import load_config
from topic_relevance.core.errors import InvalidQueryError, TopicRelevanceError
from topic_relevance.core.models import ConfidenceLevel, SearchResponse, SearchResult
from topic_relevance.data.upload_files import UploadedFile

_PLACEHOLDER = "e.g., football transfer, oscar nominations, mobile phones"
_REFERENCE, _OWN = "Reference collection", "My collection"
_LEVELS = {
    ConfidenceLevel.HIGH: "high",
    ConfidenceLevel.MEDIUM: "medium",
    ConfidenceLevel.LOW: "low",
}
_UPLOAD_TYPES = ["txt", "zip", "csv"]
_MARKDOWN_SPECIAL = frozenset("\\`*_{}[]()#+-.!|<>~$")


@st.cache_resource(show_spinner="Loading the index…")
def _reference_service() -> SearchService:
    return SearchService.from_dataset(load_config())


@st.cache_resource(show_spinner="Processing files and building the index…", max_entries=1)
def _uploaded_service(files: tuple[UploadedFile, ...]) -> tuple[SearchService, UploadReport]:
    return SearchService.from_upload(load_config(), files)


def _choose_service() -> SearchService | None:
    source = st.radio("Document collection", (_REFERENCE, _OWN), horizontal=True)
    if source == _REFERENCE:
        return _reference_service()
    uploads = st.file_uploader(
        ".txt files, a .zip archive of .txt files, or a .csv table with a text column (UTF-8)",
        type=_UPLOAD_TYPES,
        accept_multiple_files=True,
    )
    if not uploads:
        st.info("Upload at least two English text files")
        return None
    files = tuple(UploadedFile(u.name, u.getvalue()) for u in uploads)
    service, report = _uploaded_service(files)
    _show_upload_report(report)
    return service


def _show_upload_report(report: UploadReport) -> None:
    st.success(f"Documents accepted: {report.accepted}")
    if report.skipped:
        with st.expander(f"Files skipped: {len(report.skipped)}"):
            for name, reason in report.skipped:
                st.markdown(f"- **{name}** — {reason}")


def _confidence(result: SearchResult, levels_only: bool) -> str:
    level = _LEVELS[result.level]
    return level if levels_only else f"{result.confidence:.0%} · {level}"


def _results_table(response: SearchResponse, levels_only: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "#": [r.rank for r in response.results],
            "Document": [r.title for r in response.results],
            "Similarity": [round(r.score, 3) for r in response.results],
            "Confidence": [_confidence(r, levels_only) for r in response.results],
            "Topic": [r.label or "—" for r in response.results],
        }
    )


def _show_messages(service: SearchService, response: SearchResponse) -> None:
    if not response.known_terms:
        st.warning(f'No query word occurs in the collection: "{response.query}"')
        return
    if response.unknown_terms:
        st.info(
            "Ignored terms (after stemming) that are not in the collection: "
            + ", ".join(response.unknown_terms)
        )
    if not response.calibrated:
        st.warning("Confidence is not calibrated: similarity is shown. Run scripts/build_index.py")
    elif service.info.transferred_calibration:
        st.info(
            "Confidence is approximate: your collection has no labelled queries, so the "
            "calibration is transferred from the reference datasets and only the level is shown"
        )
    if not response.results:
        st.info("No documents share terms with the query")


def _show_details(service: SearchService, response: SearchResponse, row: int) -> None:
    result = response.results[row]
    with st.expander(f"Document #{result.rank}: {result.title}", expanded=True):
        terms = " · ".join(f"{t.term} {t.contribution:.3f}" for t in result.explanation)
        st.markdown(f"**Terms that influenced the score:** {terms}")
        segments = service.highlighted_text(result.doc_id, response.known_terms)
        st.markdown("".join(_segment_markdown(s.text, s.highlighted) for s in segments))


def _segment_markdown(text: str, highlighted: bool) -> str:
    escaped = "".join("\\" + ch if ch in _MARKDOWN_SPECIAL else ch for ch in text)
    escaped = escaped.replace("\n", "  \n")  # у Markdown перенос рядка — два пробіли в кінці
    return f"**{escaped}**" if highlighted else escaped


def main() -> None:
    st.set_page_config(page_title="Topic relevance", layout="wide")
    st.title("Assessing document relevance to a user-selected topic")
    st.caption("Topic-based document search with TF-IDF and a confidence estimate")
    try:
        service = _choose_service()
    except TopicRelevanceError as exc:
        st.error(str(exc))
        return
    if service is None:
        return
    info = service.info
    topics = f"; topics: {', '.join(info.topics)}" if info.topics else ""
    st.markdown(f"**Collection:** {info.title} — {info.documents} documents{topics}")
    _search_form(service)
    if "query" not in st.session_state:
        return
    try:
        response = service.search(*st.session_state["query"])
    except InvalidQueryError as exc:
        st.warning(str(exc))
        return
    _show_messages(service, response)
    if response.results:
        _show_results(service, response)


def _search_form(service: SearchService) -> None:
    low, high, default = service.top_k_range
    with st.form("search"):
        query = st.text_input("Topic", placeholder=_PLACEHOLDER)
        top_k = st.slider("Number of results", low, high, default)
        submitted = st.form_submit_button("Search")
    if submitted:
        st.session_state["query"] = (query, top_k)


def _show_results(service: SearchService, response: SearchResponse) -> None:
    st.markdown(f"Documents sharing terms with the query: **{response.matched_documents}**")
    event = st.dataframe(
        _results_table(response, service.info.transferred_calibration),
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        width="stretch",
    )
    selected = event.selection.rows if event and event.selection else []
    if selected:
        _show_details(service, response, selected[0])
    else:
        st.caption("Click a table row to view the document")


main()
