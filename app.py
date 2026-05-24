import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from core.llm_setup import setup_llm
from core.router import build_router
from core.duckdb_engine import (
    get_table_profile,
    load_file_into_duckdb,
    suggest_table_questions,
)
from core.vector_engine import index_document
from core.mcp_client import ensure_mcp_server_started

def _start_mcp_server_once():
    return ensure_mcp_server_started()


UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./data/uploads")
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Genie", page_icon="🧞", layout="wide")


# ── Session state initialisation ──────────────────────────────────────────────

def _init_state():
    _start_mcp_server_once()

    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.vector_collection = f"genie_docs_{st.session_state.session_id}"

    if "llm" not in st.session_state:
        with st.spinner("Loading LLM and embeddings…"):
            llm, embed = setup_llm()
            st.session_state.llm = llm
            st.session_state.embed = embed

    if "router" not in st.session_state:
        st.session_state.router = None  # built lazily / after uploads

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "loaded_tables" not in st.session_state:
        st.session_state.loaded_tables = []

    if "loaded_table_labels" not in st.session_state:
        st.session_state.loaded_table_labels = {}

    if "table_profiles" not in st.session_state:
        st.session_state.table_profiles = {}

    if "suggested_questions" not in st.session_state:
        st.session_state.suggested_questions = []

    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None

    if "indexed_docs" not in st.session_state:
        st.session_state.indexed_docs = []

    if "router_dirty" not in st.session_state:
        st.session_state.router_dirty = True  # build on first use


def _get_router():
    if st.session_state.router is None or st.session_state.router_dirty:
        with st.spinner("Building query router…"):
            st.session_state.router = build_router(
                st.session_state.llm,
                duckdb_tables=st.session_state.loaded_tables,
                duckdb_labels=st.session_state.loaded_table_labels,
                doc_names=st.session_state.indexed_docs,
                vector_collection_name=st.session_state.vector_collection,
            )
            st.session_state.router_dirty = False
    return st.session_state.router


def _add_suggestions(questions):
    existing = list(st.session_state.suggested_questions)
    for question in questions:
        if question not in existing:
            existing.append(question)
    st.session_state.suggested_questions = existing[-8:]


def _handle_suggested_question(question: str):
    st.session_state.pending_query = question


# ── Sidebar ────────────────────────────────────────────────────────────────────

def _render_sidebar():
    with st.sidebar:
        st.title("🧞 Genie")
        st.caption("Multi-source natural language assistant")

        st.divider()
        st.subheader("Data Sources")

        # ── Flipkart / Databricks (always on) ─────────────────────────────
        st.markdown("**Databricks**")
        st.success("flipkart_data ✓", icon="🗄️")

        # ── Upload CSV / Excel ─────────────────────────────────────────────
        st.markdown("**Upload CSV / Excel**")
        csv_file = st.file_uploader(
            "Drop a CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            key="csv_uploader",
        )
        if csv_file:
            base_table_name = Path(csv_file.name).stem.lower().replace(" ", "_").replace("-", "_")
            table_name = f"t_{st.session_state.session_id[:12]}_{base_table_name}"
            save_path = os.path.join(UPLOAD_DIR, csv_file.name)
            with open(save_path, "wb") as f:
                f.write(csv_file.getbuffer())
            with st.spinner(f"Loading {csv_file.name} into DuckDB…"):
                try:
                    schema = load_file_into_duckdb(save_path, table_name)
                    if table_name not in st.session_state.loaded_tables:
                        st.session_state.loaded_tables.append(table_name)
                        st.session_state.loaded_table_labels[table_name] = csv_file.name
                        st.session_state.table_profiles[table_name] = get_table_profile(table_name)
                        _add_suggestions(suggest_table_questions(table_name, csv_file.name))
                        st.session_state.router_dirty = True
                    st.success(f"Loaded `{csv_file.name}` for this session")
                except Exception as e:
                    st.error(f"Failed to load: {e}")

        if st.session_state.loaded_tables:
            for t in st.session_state.loaded_tables:
                st.caption(f"  • {t}")

        # ── Upload PDF / Text ──────────────────────────────────────────────
        st.markdown("**Upload PDF / Text**")
        doc_file = st.file_uploader(
            "Drop a PDF or text file",
            type=["pdf", "txt", "md"],
            key="doc_uploader",
        )
        if doc_file:
            save_path = os.path.join(UPLOAD_DIR, doc_file.name)
            with open(save_path, "wb") as f:
                f.write(doc_file.getbuffer())
            with st.spinner(f"Indexing {doc_file.name}…"):
                try:
                    chunks = index_document(
                        save_path,
                        doc_file.name,
                        collection_name=st.session_state.vector_collection,
                    )
                    if doc_file.name not in st.session_state.indexed_docs:
                        st.session_state.indexed_docs.append(doc_file.name)
                        _add_suggestions([
                            f"What is {doc_file.name} about?",
                            f"Summarize the key points in {doc_file.name}.",
                            f"What are the important rules or requirements in {doc_file.name}?",
                        ])
                        st.session_state.router_dirty = True
                    st.success(f"Indexed {chunks} chunks")
                except Exception as e:
                    st.error(f"Failed to index: {e}")

        if st.session_state.indexed_docs:
            for d in st.session_state.indexed_docs:
                st.caption(f"  • {d}")

        # ── Fetch URL ────────────────────────────────────────────────────────────────
        # ── Fetch URL ────────────────────────────────────────────────────────────────
        st.markdown("**Fetch URL**")

        def _handle_url_submit():
            url = st.session_state.url_input.strip()
            if url:
                if not url.startswith(("http://", "https://")):
                    st.session_state.url_warning = True
                else:
                    st.session_state.pending_query = f"Fetch and summarize {url}"
                st.session_state.url_input = ""

        st.text_input(
            "Paste a URL to fetch its content",
            placeholder="https://example.com",
            key="url_input",
            on_change=_handle_url_submit,
        )
        if st.session_state.pop("url_warning", False):
            st.warning("URL must start with http:// or https://")

        st.divider()
        
        # ── MCP Export ───────────────────────────────────────────────────────────
        st.markdown("**MCP Export**")
        
        def _export_mcp_params():
            from core.duckdb_engine import get_table_schema
            from core.vector_engine import list_indexed_doc_names
            
            tables = st.session_state.loaded_tables
            schemas = {}
            for t in tables:
                schemas[t] = get_table_schema(t)
            
            docs = st.session_state.indexed_docs
            col_name = st.session_state.vector_collection
            
            params = {
                "duckdb_table_names": tables,
                "duckdb_table_schemas": schemas,
                "indexed_doc_names": docs,
                "vector_collection_name": col_name,
            }
            
            import json
            st.session_state.mcp_export = json.dumps(params, indent=2)
        
        if st.button("Copy MCP params"):
            _export_mcp_params()
        
        if "mcp_export" in st.session_state:
            st.text_area("MCP Parameters", st.session_state.mcp_export, height=150, key="mcp_out")
            st.caption("Use these params with ask_genie MCP tool")
        
        if st.button("Reset chat"):
            st.session_state.messages = []
            st.rerun()

        st.caption("Powered by LlamaIndex · Ollama · Databricks · DuckDB · ChromaDB · MCP")


# ── Chat UI ────────────────────────────────────────────────────────────────────

def _render_insights():
    has_sources = st.session_state.loaded_tables or st.session_state.indexed_docs
    if not has_sources:
        return

    st.subheader("Workspace Insights")

    if st.session_state.table_profiles:
        for table, profile in st.session_state.table_profiles.items():
            label = st.session_state.loaded_table_labels.get(table, table)
            with st.expander(f"{label} profile", expanded=True):
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows", f"{profile['rows']:,}")
                c2.metric("Columns", len(profile["columns"]))
                missing = sum(profile["null_counts"].values())
                c3.metric("Missing cells", f"{missing:,}")

                columns = [
                    {
                        "column": col["name"],
                        "type": col["type"],
                        "missing": profile["null_counts"].get(col["name"], 0),
                    }
                    for col in profile["columns"]
                ]
                st.dataframe(columns, use_container_width=True, hide_index=True)
                st.dataframe(profile["sample"], use_container_width=True, hide_index=True)

    if st.session_state.indexed_docs:
        with st.expander("Indexed documents", expanded=True):
            for doc_name in st.session_state.indexed_docs:
                st.caption(doc_name)

    if st.session_state.suggested_questions:
        st.markdown("**Suggested questions**")
        cols = st.columns(2)
        for idx, question in enumerate(st.session_state.suggested_questions):
            with cols[idx % 2]:
                st.button(
                    question,
                    key=f"suggested_question_{idx}_{hash(question)}",
                    on_click=_handle_suggested_question,
                    args=(question,),
                    use_container_width=True,
                )


def _render_chat():
    st.title("🧞 Genie — Ask your data anything")

    _render_insights()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    query = st.chat_input("Ask about Flipkart products, your CSV, uploaded docs, or paste a URL…")
    query = st.session_state.pending_query or query
    st.session_state.pending_query = None
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    router = _get_router()

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                response = router.query(query)
                answer = str(response)
            except Exception as e:
                answer = f"Sorry, I encountered an error: {e}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})


# ── Entry point ────────────────────────────────────────────────────────────────

_init_state()
_render_sidebar()
_render_chat()
