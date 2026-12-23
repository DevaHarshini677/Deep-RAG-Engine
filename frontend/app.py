
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import (
    DeepRAGClient,
    APIClientError,
    MAX_UPLOAD_SIZE_MB,
    MAX_UPLOAD_SIZE_BYTES
)


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Deep RAG Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# Custom Styling
# --------------------------------------------------

css_path = Path(__file__).resolve().parent / "styles.css"

if css_path.is_file():
    st.markdown(
        "<style>"
        + css_path.read_text(encoding="utf-8-sig")
        + "</style>",
        unsafe_allow_html=True
    )


# --------------------------------------------------
# Session State
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# API Client Initialization
# --------------------------------------------------

client = DeepRAGClient()

backend_available = False
health_data = {}
statistics = {}
document_data = {}
connection_error = None
statistics_error = None
documents_error = None


# --------------------------------------------------
# Backend Health Check
# --------------------------------------------------

try:

    health_data = client.health_check()

    backend_available = (
        health_data.get("status") == "healthy"
    )

    if not backend_available:
        connection_error = "Backend is not healthy."

except APIClientError as error:

    connection_error = str(error)


# --------------------------------------------------
# Retrieve Live Backend Data
# --------------------------------------------------

if backend_available:

    try:

        statistics = client.get_statistics()

    except APIClientError as error:

        statistics_error = str(error)

    try:

        document_data = client.get_documents()

    except APIClientError as error:

        documents_error = str(error)


# --------------------------------------------------
# Dashboard Values
# --------------------------------------------------

total_documents = statistics.get(
    "unique_documents",
    document_data.get("total_documents", "—")
)

total_chunks = statistics.get(
    "total_indexed_chunks",
    document_data.get("total_indexed_chunks", "—")
)

documents = document_data.get("documents", [])


# --------------------------------------------------
# Source Evidence Rendering
# --------------------------------------------------

def format_score(value):

    if value is None:
        return "N/A"

    try:
        return f"{float(value):.4f}"

    except (TypeError, ValueError):
        return "N/A"


def render_sources(sources):

    if not sources:
        return

    st.markdown(
        f"**Supporting Evidence ({len(sources)} sources)**"
    )

    for source in sources:

        source_id = source.get("source_id", "?")

        filename = source.get(
            "source", "Unknown document"
        )

        page = source.get("page")

        title = f"Source {source_id} - {filename}"

        if page is not None:
            title += f" | Page {page}"

        with st.expander(title, expanded=False):

            st.markdown("**Document Information**")

            st.text(f"Document: {filename}")

            if page is not None:
                st.text(f"Page: {page}")

            retrieval_mode = source.get(
                "retrieval_mode", "Unknown"
            )

            st.caption(
                f"Retrieval method: {retrieval_mode}"
            )

            if source.get("reranking_enabled"):

                st.caption(
                    "Cross-encoder reranking enabled"
                )

            st.divider()

            st.markdown("**Retrieved Evidence**")

            evidence = source.get("text", "")

            if evidence:

                st.text(evidence)

            else:

                st.info("No evidence text available.")

            st.divider()

            st.markdown("**Retrieval Scores**")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Semantic Score",
                    format_score(
                        source.get("semantic_score")
                    )
                )

            with col2:

                st.metric(
                    "BM25 Score",
                    format_score(
                        source.get("keyword_score")
                    )
                )

            with col3:

                st.metric(
                    "Rerank Score",
                    format_score(
                        source.get("rerank_score")
                    )
                )

            st.caption(
                "Scores are model-specific ranking values, "
                "not confidence percentages."
            )

            st.markdown("**Ranking Information**")

            ranking = [
                {
                    "Metric": "Semantic Rank",
                    "Value": str(
                        source.get("semantic_rank")
                        if source.get("semantic_rank") is not None
                        else "N/A"
                    )
                },
                {
                    "Metric": "Keyword Rank",
                    "Value": str(
                        source.get("keyword_rank")
                        if source.get("keyword_rank") is not None
                        else "N/A"
                    )
                },
                {
                    "Metric": "Rerank Rank",
                    "Value": str(
                        source.get("rerank_rank")
                        if source.get("rerank_rank") is not None
                        else "N/A"
                    )
                },
                {
                    "Metric": "Retrieval Score",
                    "Value": format_score(
                        source.get("retrieval_score")
                    )
                }
            ]

            st.dataframe(
                pd.DataFrame(ranking),
                use_container_width=True,
                hide_index=True
            )


# --------------------------------------------------
# Sidebar
# --------------------------------------------------


def format_percentage(value):
    if value is None:
        return "N/A"
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "N/A"


def metric_value(value):
    if isinstance(value, (list, dict)):
        return len(value)
    return value if value is not None else "N/A"


latest_result = st.session_state.get(
    "last_query_result"
) or {}

citation = latest_result.get(
    "citation_validation"
) or {}

grounding = latest_result.get(
    "grounding_validation"
) or {}

latest_grounding_score = (
    latest_result.get("grounding_score")
    if latest_result.get("grounding_validation_applied")
    else None
)

latest_citation_rate = citation.get(
    "citation_validity_rate"
)


with st.sidebar:

    st.title("🧠 Deep RAG Engine")

    st.caption("Intelligent Document Assistant")

    st.divider()

    st.subheader("Backend Status")

    if backend_available:

        st.success("Backend Connected")

        st.caption(
            f"Service: {health_data.get('service', 'Deep RAG Engine')}"
        )

        st.caption(
            f"API Version: {health_data.get('version', 'Unknown')}"
        )

    else:

        st.error("Backend Disconnected")

        if connection_error:
            st.caption(connection_error)

    st.caption(f"API: {client.base_url}")

    if st.button(
        "Refresh Connection",
        use_container_width=True
    ):
        st.rerun()

    st.divider()


    # Document Upload

    st.subheader("Document Upload")

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "txt", "docx"],
        help=f"Maximum file size: {MAX_UPLOAD_SIZE_MB} MB"
    )

    st.caption(
        f"Backend upload limit: {MAX_UPLOAD_SIZE_MB} MB"
    )

    upload_valid = False

    if uploaded_file is not None:

        st.caption(
            f"Selected file: {uploaded_file.name}"
        )

        st.caption(
            f"Size: {uploaded_file.size / 1024:.2f} KB"
        )

        if uploaded_file.size == 0:

            st.error("The selected document is empty.")

        elif uploaded_file.size > MAX_UPLOAD_SIZE_BYTES:

            st.error(
                f"File exceeds the {MAX_UPLOAD_SIZE_MB} MB limit."
            )

        else:

            upload_valid = True

    if st.button(
        "Index Document",
        use_container_width=True,
        disabled=not (backend_available and upload_valid)
    ):

        st.session_state.pop("upload_result", None)

        try:

            with st.spinner(
                "Processing and indexing document..."
            ):

                result = client.upload_document(
                    filename=uploaded_file.name,
                    content=uploaded_file.getvalue(),
                    content_type=(
                        uploaded_file.type
                        or "application/octet-stream"
                    )
                )

            st.session_state.upload_result = result

            st.rerun()

        except APIClientError as error:

            st.error(f"Upload failed: {error}")

    upload_result = st.session_state.get("upload_result")

    if upload_result:

        status = upload_result.get("status")

        if status == "indexed":

            st.success("Document indexed successfully.")

            st.caption(
                f"Document: {upload_result.get('source')}"
            )

            st.caption(
                f"New chunks: {upload_result.get('indexed_chunks', 0)}"
            )

        elif status == "duplicate":

            st.warning(
                "Duplicate document detected and skipped."
            )

            duplicate_type = upload_result.get(
                "duplicate_type"
            )

            if duplicate_type:

                st.caption(
                    f"Duplicate type: {duplicate_type}"
                )

            original = (
                upload_result.get("original_document")
                or {}
            )

            if original:

                st.caption(
                    f"Original document: {original.get('source')}"
                )

            st.caption("New chunks: 0")

        elif status == "empty":

            st.warning(
                "Document contains no extractable text."
            )

        else:

            st.warning("Unexpected indexing response.")

        if st.button(
            "Dismiss Upload Result",
            use_container_width=True
        ):

            st.session_state.pop("upload_result", None)

            st.rerun()

    st.divider()


    # Retrieval Settings

    st.subheader("Retrieval Settings")

    top_k = st.slider(
        "Number of context chunks",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of document chunks to retrieve"
    )

    st.divider()


    # Index Management

    st.subheader("Index Management")

    st.caption(
        "Save or restore your document index locally."
    )

    st.caption(
        "Saving replaces the previous snapshot and stores "
        "extracted document content without encryption."
    )

    confirm_load = st.checkbox(
        "Confirm index replacement",
        key="confirm_index_load",
        help=(
            "Loading replaces the active index and "
            "discards unsaved changes."
        )
    )

    can_save = (
        backend_available
        and isinstance(total_chunks, int)
        and total_chunks > 0
    )

    save_col, load_col = st.columns(2)

    with save_col:

        if st.button(
            "Save Index",
            use_container_width=True,
            disabled=not can_save
        ):

            st.session_state.pop("index_result", None)

            try:

                with st.spinner("Saving index..."):
                    result = client.save_index()

                st.session_state.index_result = {
                    "operation": "save",
                    "result": result
                }

                st.rerun()

            except APIClientError as error:

                st.error(f"Save failed: {error}")

    with load_col:

        if st.button(
            "Load Index",
            use_container_width=True,
            disabled=not (
                backend_available and confirm_load
            )
        ):

            st.session_state.pop("index_result", None)

            try:

                with st.spinner("Loading index..."):
                    result = client.load_index()

                st.session_state.messages = []

                st.session_state.pop(
                    "last_query_result", None
                )

                st.session_state.pop(
                    "upload_result", None
                )

                st.session_state.index_result = {
                    "operation": "load",
                    "result": result
                }

                st.rerun()

            except APIClientError as error:

                st.error(f"Load failed: {error}")

    index_result = st.session_state.get("index_result")

    if index_result:

        result = index_result.get("result") or {}

        operation = index_result.get("operation")

        if operation == "save":

            st.success("Index saved successfully.")

        elif operation == "load":

            st.success("Index loaded successfully.")

        st.caption(
            "Indexed chunks: "
            + str(result.get("total_indexed_chunks", "N/A"))
        )

        if st.button(
            "Dismiss Index Result",
            use_container_width=True
        ):

            st.session_state.pop("index_result", None)

            st.rerun()

    st.divider()

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.session_state.pop("last_query_result", None)

        st.rerun()

    st.caption("Deep RAG Engine | Version 1.0.0")


# --------------------------------------------------
# Main Header
# --------------------------------------------------

st.title("Deep RAG Engine")

st.markdown(
    "An advanced Retrieval-Augmented Generation "
    "platform for intelligent document understanding."
)

if not backend_available:

    st.warning(
        "The backend is unavailable. Start FastAPI "
        "and click Refresh Connection."
    )

if statistics_error:

    st.warning(
        f"Unable to retrieve statistics: {statistics_error}"
    )

if documents_error:

    st.warning(
        f"Unable to retrieve documents: {documents_error}"
    )

st.divider()


# --------------------------------------------------
# Live Dashboard Metrics
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Indexed Documents",
        total_documents
    )

with col2:

    st.metric(
        "Total Chunks",
        total_chunks
    )

with col3:

    st.metric("Grounding Score", format_percentage(latest_grounding_score))

with col4:

    st.metric("Citation Validity", format_percentage(latest_citation_rate))

if backend_available:

    st.caption(
        "Document metrics are retrieved from the FastAPI backend."
    )

else:

    st.caption(
        "Live metrics are unavailable while the backend is offline."
    )

st.divider()


# --------------------------------------------------
# Main Navigation
# --------------------------------------------------

chat_tab, documents_tab, analytics_tab, about_tab = st.tabs(
    [
        "💬 Chat Assistant",
        "📁 Documents",
        "📊 Analytics",
        "ℹ️ About"
    ]
)


# --------------------------------------------------
# Chat Assistant
# --------------------------------------------------

with chat_tab:

    st.subheader("Document Intelligence Assistant")

    st.caption(
        "Ask questions and receive answers supported "
        "by evidence from your indexed documents."
    )

    st.caption(
        "Relevant document excerpts and questions may be "
        "sent to Gemini for answer generation and validation."
    )

    chat_ready = (
        backend_available
        and isinstance(total_chunks, int)
        and total_chunks > 0
    )

    if not backend_available:

        st.warning("Connect the backend to continue.")

    elif not chat_ready:

        st.info(
            "Upload and index a document "
            "before asking questions."
        )

    elif not st.session_state.messages:

        st.info(
            "Your documents are ready. "
            "Ask a question to start exploring."
        )


    # Display previous conversation

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                status = message.get("answer_status")

                if status == "grounding_validated":

                    st.success("Grounding validation passed.")

                elif status == "citation_validated":

                    st.info("Citation validation passed.")

                elif status == "insufficient_context":

                    st.warning(
                        "Insufficient document evidence."
                    )

                elif status:

                    st.caption(
                        f"Answer status: {status}"
                    )

                render_sources(
                    message.get("sources", [])
                )


    # Accept user question

    question = st.chat_input(
        "Ask a question about your documents...",
        disabled=not chat_ready,
        max_chars=2000
    )

    if question:

        question = question.strip()

        if question:

            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": question
                }
            )

            with st.chat_message("user"):

                st.markdown(question)

            with st.chat_message("assistant"):

                try:

                    with st.spinner(
                        "Retrieving evidence and generating answer..."
                    ):

                        result = client.ask_question(
                            question=question,
                            top_k=top_k
                        )

                    answer = result.get("answer")

                    if not isinstance(answer, str) or not answer.strip():

                        raise APIClientError(
                            "Backend returned an empty answer."
                        )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "answer_status": result.get(
                                "answer_status"
                            ),
                            "sources": result.get(
                                "sources", []
                            ),
                            "result": result
                        }
                    )

                    st.session_state.last_query_result = result

                except APIClientError as error:

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": (
                                f"Unable to answer the question: {error}"
                            ),
                            "answer_status": "request_failed"
                        }
                    )

                    st.session_state.pop(
                        "last_query_result", None
                    )

            st.rerun()


# --------------------------------------------------
# Document Management
# --------------------------------------------------

with documents_tab:

    st.subheader("Indexed Documents")

    if not backend_available:

        st.warning(
            "Backend connection is required."
        )

    elif documents_error:

        st.error(documents_error)

    elif not documents:

        st.info(
            "No indexed documents found."
        )

    else:

        document_rows = []

        for document in documents:

            document_rows.append(
                {
                    "Document": document["source"],
                    "Format": document["file_type"].upper(),
                    "Chunks": document["chunk_count"],
                    "Document ID": document["document_id"]
                }
            )

        document_df = pd.DataFrame(document_rows)

        st.dataframe(
            document_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Total registered documents: {len(documents)}"
        )

    st.divider()

    st.markdown("#### Document Statistics")

    if statistics:

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Unique Documents",
                statistics.get("unique_documents", 0)
            )

        with col2:

            st.metric(
                "Skipped Duplicates",
                statistics.get("skipped_duplicates", 0)
            )

        with col3:

            st.metric(
                "Registered Chunks",
                statistics.get("total_registered_chunks", 0)
            )

        if statistics.get("duplicate_detection_enabled"):

            st.success(
                "Duplicate detection is enabled."
            )

        else:

            st.warning(
                "Duplicate detection is disabled."
            )

        untracked_chunks = statistics.get(
            "untracked_chunks",
            0
        )

        if untracked_chunks > 0:

            st.warning(
                f"{untracked_chunks} chunks are not associated "
                "with registered documents."
            )

    else:

        st.info(
            "Document statistics are unavailable."
        )

    st.divider()

    st.markdown("#### Supported Document Formats")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("**PDF Documents**")
        st.caption("Reports, research papers and resumes")

    with col2:

        st.markdown("**Word Documents**")
        st.caption("DOCX files and text documents")

    with col3:

        st.markdown("**Plain Text**")
        st.caption("TXT files and textual datasets")


# --------------------------------------------------
# Analytics
# --------------------------------------------------

with analytics_tab:

    st.subheader("Retrieval and Grounding Analytics")

    st.caption(
        "Monitor retrieval, citations and grounding verification."
    )

    st.markdown("### Session Overview")

    messages = [
        m for m in st.session_state.messages
        if m.get("role") == "assistant"
    ]

    statuses = [
        m.get("answer_status") or "unknown"
        for m in messages
    ]

    a, b, c, d = st.columns(4)

    a.metric("Questions Processed", len(messages))

    b.metric(
        "Grounding Validated",
        statuses.count("grounding_validated")
    )

    c.metric(
        "Insufficient Context",
        statuses.count("insufficient_context")
    )

    d.metric(
        "Request Failures",
        statuses.count("request_failed")
    )

    if statuses:

        status_df = (
            pd.Series(statuses)
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Count")
        )

        fig = px.bar(
            status_df,
            x="Status",
            y="Count",
            color="Status",
            text_auto=True,
            template="plotly_dark",
            title="Session Answer Status Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="session_status_chart"
        )

    st.divider()

    st.markdown("### Latest Query Analysis")

    if not latest_result:

        st.info(
            "Ask a question in Chat Assistant "
            "to generate analytics."
        )

    else:

        st.markdown("**Original Question**")
        st.text(latest_result.get("question") or "N/A")

        st.markdown("**Rewritten Query**")
        st.text(
            latest_result.get("rewritten_query") or "N/A"
        )

        st.caption(
            "Answer status: "
            + str(latest_result.get("answer_status"))
        )

        a, b, c = st.columns(3)

        a.metric(
            "Grounding Score",
            format_percentage(latest_grounding_score)
        )

        b.metric(
            "Citation Validity",
            format_percentage(latest_citation_rate)
        )

        c.metric(
            "Acceptance Rate",
            format_percentage(
                latest_result.get("acceptance_rate")
            )
        )

        st.caption(
            "Validation scores are not overall model accuracy."
        )

        st.divider()

        st.markdown("### Retrieval Statistics")

        a, b, c, d = st.columns(4)

        a.metric(
            "Retrieved Chunks",
            metric_value(latest_result.get("retrieved_chunks"))
        )

        b.metric(
            "Candidate Chunks",
            metric_value(latest_result.get("candidate_chunks"))
        )

        c.metric(
            "Accepted Chunks",
            metric_value(latest_result.get("accepted_chunks"))
        )

        d.metric(
            "Rejected Chunks",
            metric_value(latest_result.get("rejected_chunks"))
        )

        if not latest_result.get("relevance_filtering_enabled"):
            st.info(
                "Hard relevance filtering is disabled "
                "pending threshold calibration."
            )

        st.divider()

        st.markdown("### Source Retrieval Performance")

        sources = latest_result.get("sources") or []

        if sources:

            options = {
                "Semantic Similarity": "semantic_score",
                "BM25 Keyword Score": "keyword_score",
                "Hybrid Retrieval Score": "retrieval_score",
                "Cross-Encoder Reranking": "rerank_score"
            }

            selected = st.selectbox(
                "Select retrieval metric",
                list(options)
            )

            rows = [
                {
                    "Source": f"Source {s.get('source_id')}",
                    "Document": s.get("source"),
                    "Score": s.get(options[selected])
                }
                for s in sources
                if s.get(options[selected]) is not None
            ]

            if rows:

                fig = px.bar(
                    pd.DataFrame(rows),
                    x="Source",
                    y="Score",
                    hover_data=["Document"],
                    text_auto=".4f",
                    template="plotly_dark",
                    title=selected
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="retrieval_score_chart"
                )

            else:
                st.info("Selected score is unavailable.")

            st.caption(
                "Charts represent cited sources only. "
                "Retrieval scores use different scales."
            )

            st.dataframe(
                pd.DataFrame([
                    {
                        "Source": s.get("source_id"),
                        "Document": s.get("source"),
                        "Page": s.get("page"),
                        "Semantic": s.get("semantic_score"),
                        "BM25": s.get("keyword_score"),
                        "Hybrid": s.get("retrieval_score"),
                        "Reranking": s.get("rerank_score")
                    }
                    for s in sources
                ]),
                hide_index=True,
                use_container_width=True
            )

        else:
            st.info("No cited source metrics available.")

        st.divider()

        st.markdown("### Citation Validation")

        if citation:

            a, b, c = st.columns(3)

            a.metric(
                "Citation Count",
                metric_value(citation.get("citation_count"))
            )

            b.metric(
                "Unique Citations",
                metric_value(citation.get("unique_citation_count"))
            )

            c.metric(
                "Repeated Citations",
                metric_value(citation.get("duplicate_citation_count"))
            )

            if citation.get("is_abstention"):
                st.info("Citation validation is not applicable.")
            elif citation.get("is_valid"):
                st.success("Citation validation passed.")
            else:
                st.warning("Citation validation did not pass.")

            with st.expander("Citation Validation Details"):
                st.json(citation)

        else:
            st.info("Citation validation unavailable.")

        st.divider()

        st.markdown("### Claim-Level Grounding Verification")

        if grounding:

            a, b, c, d = st.columns(4)

            a.metric(
                "Total Claims",
                metric_value(grounding.get("total_claims"))
            )

            b.metric(
                "Supported",
                metric_value(grounding.get("supported_claims"))
            )

            c.metric(
                "Unsupported",
                metric_value(grounding.get("unsupported_claims"))
            )

            d.metric(
                "Contradicted",
                metric_value(grounding.get("contradicted_claims"))
            )

            if grounding.get("is_grounded"):
                st.success(
                    "All evaluated claims were classified as supported."
                )
            elif grounding.get("error"):
                st.warning("Grounding verification could not complete.")
            else:
                st.warning("Grounding verification did not pass.")

            claims = grounding.get("claims") or []

            if claims:

                st.dataframe(
                    pd.DataFrame([
                        {
                            "Claim": claim.get("claim"),
                            "Sources": ", ".join(
                                str(i) for i in
                                (claim.get("source_ids") or [])
                            ),
                            "Status": claim.get("label"),
                            "Reason": claim.get("reason")
                        }
                        for claim in claims
                    ]),
                    hide_index=True,
                    use_container_width=True
                )

            counts = pd.DataFrame({
                "Status": [
                    "Supported",
                    "Unsupported",
                    "Contradicted"
                ],
                "Count": [
                    grounding.get("supported_claims") or 0,
                    grounding.get("unsupported_claims") or 0,
                    grounding.get("contradicted_claims") or 0
                ]
            })

            if counts["Count"].sum() > 0:

                fig = px.pie(
                    counts,
                    names="Status",
                    values="Count",
                    hole=0.55,
                    color="Status",
                    color_discrete_map={
                        "Supported": "#22c55e",
                        "Unsupported": "#f59e0b",
                        "Contradicted": "#ef4444"
                    },
                    template="plotly_dark",
                    title="Claim Verification Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="claim_distribution_chart"
                )

        else:
            st.info("Grounding verification unavailable.")

    st.divider()

    st.markdown("### Index Statistics")

    if statistics:

        st.dataframe(
            pd.DataFrame([
                {
                    "Metric": key.replace("_", " ").title(),
                    "Value": str(value)
                }
                for key, value in statistics.items()
            ]),
            hide_index=True,
            use_container_width=True
        )

    else:
        st.info("Index statistics unavailable.")


# --------------------------------------------------
# About
# --------------------------------------------------

with about_tab:

    st.subheader("About Deep RAG Engine")

    st.markdown(
        """
        Deep RAG Engine is an advanced document
        intelligence system built using
        Retrieval-Augmented Generation.

        ### Core Capabilities

        - Intelligent document processing
        - Sentence-aware document chunking
        - Sentence Transformer embeddings
        - FAISS vector search
        - BM25 keyword retrieval
        - Hybrid retrieval
        - Cross-encoder reranking
        - Intelligent query rewriting
        - Gemini-powered answer generation
        - Citation validation
        - Claim-level grounding verification
        - Persistent duplicate detection

        ### Technology Stack

        **Frontend:** Streamlit

        **Backend:** FastAPI

        **Programming Language:** Python

        **Vector Database:** FAISS

        **Embedding Model:** Sentence Transformers

        **Large Language Model:** Gemini
        """
    )
