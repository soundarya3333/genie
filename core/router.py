import re
import json
from typing import Any, Sequence

from llama_index.core.query_engine import RouterQueryEngine
from llama_index.core.selectors import BaseSelector, SelectorResult, SingleSelection
from llama_index.core.tools import QueryEngineTool
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.core.llms import LLM
from llama_index.core.schema import QueryBundle

from .databricks_engine import build_databricks_engine, get_flipkart_schema
from .duckdb_engine import (
    build_duckdb_engine, list_duckdb_tables,
    get_table_schema, get_all_columns,
)
from .vector_engine import (
    build_vector_engine, has_indexed_docs,
    list_indexed_doc_names, _WrappedVectorEngine,
)
from .mcp_client import extract_url, fetch_url_with_mcp, has_url, summarize_with_mcp

# ── Keyword sets for heuristic routing ───────────────────────────────────────

# Signals the query is analytical / data-centric → prefer DuckDB over vector
_ANALYTICAL = {
    "average", "avg", "count", "total", "sum", "top", "bottom", "highest",
    "lowest", "largest", "smallest", "most", "least", "compare", "comparison",
    "trend", "rating", "review", "year", "month", "rank", "percentage",
    "distribution", "between", "vs", "versus", "analyze", "analysis",
    "identify", "find", "show", "list", "how many", "which park", "which branch",
    "extract", "common", "frequent", "theme", "complaint",
}

# Signals the query is about document text → prefer vector
_DOC_ONLY = {
    "policy", "policies", "guideline", "guidelines", "regulation", "regulations",
    "clause", "section", "act", "bylaw", "affidavit", "undertaking",
    "handbook", "circular", "notification", "ragging", "anti-ragging",
    "antiragging", "ugc", "penalty", "procedure", "rule", "rules",
}

_FLIPKART = {
    "flipkart", "flipkart_data", "product", "products", "product_name",
    "product_price", "product_category", "product_rating", "product_discount",
}

_TABULAR_SOURCE_TERMS = {
    "csv", "excel", "xlsx", "xls", "table", "tables", "tabular", "dataset",
    "dataframe", "spreadsheet", "sheet", "rows", "row", "columns", "column",
}

_DOCUMENT_SOURCE_TERMS = {
    "pdf", "document", "doc", "docs", "text", "file", "paragraph", "page",
    "pages", "chapter", "content",
}

_SUMMARY_TERMS = {
    "summary", "summarize", "summarise", "overview", "describe", "about",
    "explain", "brief", "gist",
}

_NO_DATA_TERMS = {
    "uploaded", "upload", "file", "document", "csv", "excel", "dataset",
    "table", "data",
}


# ── LLM selector (robust JSON parsing) ───────────────────────────────────────

_SELECTOR_PROMPT = """\
You are a data router. Pick the ONE source whose stored data can best answer the question.

Sources:
{choices}

Question: {query}

Decision rules (apply in this order):
1. If the question is about policies, regulations, affidavits, rules, or document text → \
choose document_vector_search.
2. If the question mentions a table/file name listed in uploaded_csv_duckdb → \
choose uploaded_csv_duckdb.
3. If the question is about Flipkart products → choose flipkart_databricks.

Reply with ONLY valid JSON, no markdown, no extra text:
{{"choice": <integer 1 to {num_choices}>, "reason": "<one line>"}}"""


class _RobustSelector(BaseSelector):
    def __init__(self, llm: LLM):
        self._llm = llm

    def _get_prompts(self):
        return {}

    def _update_prompts(self, **kwargs):
        pass

    def _select(self, choices: Sequence[Any], query: QueryBundle) -> SelectorResult:
        choice_text = "\n".join(
            f"{i+1}. [{c.name}] {c.description}" for i, c in enumerate(choices)
        )
        prompt = _SELECTOR_PROMPT.format(
            num_choices=len(choices),
            choices=choice_text,
            query=query.query_str,
        )
        raw = str(self._llm.complete(prompt)).strip()
        index = self._parse_choice(raw, len(choices))
        return SelectorResult(selections=[SingleSelection(index=index, reason=raw)])

    def _parse_choice(self, text: str, num_choices: int) -> int:
        match = re.search(r'\{[^{}]*"choice"\s*:\s*(\d+)[^{}]*\}', text)
        if match:
            try:
                idx = int(json.loads(match.group(0))["choice"]) - 1
                if 0 <= idx < num_choices:
                    return idx
            except Exception:
                pass
        for n in re.findall(r'\b([1-9]\d*)\b', text):
            idx = int(n) - 1
            if 0 <= idx < num_choices:
                return idx
        return 0

    async def _aselect(self, choices, query) -> SelectorResult:
        return self._select(choices, query)


# ── Engine adapters ───────────────────────────────────────────────────────────

class _VectorEngineAdapter(CustomQueryEngine):
    wrapped_engine: Any = None

    def custom_query(self, query_str: str) -> str:
        return self.wrapped_engine.custom_query(query_str)


class _NoDataEngine(CustomQueryEngine):
    message: str = "No data available."

    def custom_query(self, query_str: str) -> str:
        return self.message


class _MCPFetchEngine(CustomQueryEngine):
    llm: LLM

    def custom_query(self, query_str: str) -> str:
        url = extract_url(query_str)
        if not url:
            return "Please include a full URL beginning with http:// or https://."

        fetched = fetch_url_with_mcp(url)
        if fetched.startswith(("MCP fetch error", "Direct fetch error")):
            return f"**[MCP Fetch]**\n\n{fetched}"

        words = _tokens(query_str)
        if words & _SUMMARY_TERMS:
            summary = summarize_with_mcp(
                fetched,
                (
                    f"User request: {query_str}\n"
                    f"Source URL: {url}\n"
                    "Give a concise, accurate summary and mention notable details."
                ),
            )
            return f"**[MCP Fetch]**\n\n{summary}\n\n---\n*Source:* {url}"

        return f"**[MCP Fetch]**\n\n{fetched}\n\n---\n*Source:* {url}"


# ── Smart pre-router ──────────────────────────────────────────────────────────

def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _normalized_phrases(text: str) -> set[str]:
    lower = text.lower()
    stem = re.sub(r"\.[a-z0-9]+$", "", lower)
    phrases = {
        lower,
        stem,
        re.sub(r"[^a-z0-9]+", " ", lower).strip(),
        re.sub(r"[^a-z0-9]+", "_", lower).strip("_"),
    }
    return {p for p in phrases if len(p) > 2}


def _mentions_any_name(query: str, names: list[str]) -> bool:
    lower = query.lower()
    query_tokens = _tokens(query)
    for name in names:
        for phrase in _normalized_phrases(name):
            phrase_tokens = _tokens(phrase)
            if len(phrase) > 3 and phrase in lower:
                return True
            if phrase_tokens and phrase_tokens <= query_tokens:
                return True
    return False


def _smart_route(
    query: str,
    duckdb_meta: dict[str, list[str]],   # {table: [cols]}
    doc_names: list[str],
    has_flipkart: bool,
    duckdb_labels: dict[str, str] | None = None,
) -> str | None:
    """
    Returns 'duckdb' | 'vector' | 'databricks' | None (→ fall through to LLM selector).

    Priority order:
    1. Explicit table-name or column-name match → duckdb
    2. Strong doc-only signals (and no analytical signals) → vector
    3. Analytical signals when duckdb data exists → duckdb
    4. None → LLM decides
    """
    duckdb_labels = duckdb_labels or {}
    lower = query.lower()
    words = _tokens(lower)
    doc_hits = words & _DOC_ONLY
    analytical_hits = words & _ANALYTICAL
    tabular_hits = words & _TABULAR_SOURCE_TERMS
    document_hits = words & _DOCUMENT_SOURCE_TERMS
    summary_hits = words & _SUMMARY_TERMS

    if has_url(query):
        return "mcp"

    if has_flipkart and words & _FLIPKART:
        return "databricks"

    table_labels = [duckdb_labels.get(t, t) for t in duckdb_meta]
    if duckdb_meta and _mentions_any_name(query, table_labels):
        return "duckdb"

    if doc_names and _mentions_any_name(query, doc_names):
        return "vector"

    # 1. Table name or column name mentioned explicitly
    for table, cols in duckdb_meta.items():
        # partial table name match (e.g. "disneyland" inside "disneylandreviews")
        table_parts = re.findall(r"[a-z]+", table.lower())
        if any(p in lower and len(p) > 4 for p in table_parts):
            return "duckdb"
        # column name match
        for col in cols:
            col_lower = col.lower()
            if len(col_lower) > 3 and col_lower in lower:
                return "duckdb"

    # 2. Flipkart-specific terms → Databricks (before analytical catch-all)
    if duckdb_meta and (tabular_hits or analytical_hits):
        return "duckdb"

    # 3. Doc-only keywords — but only if docs are indexed and no analytical signals present
    if doc_names and doc_hits and not tabular_hits:
        return "vector"

    if doc_names and document_hits and not tabular_hits and not (duckdb_meta and summary_hits):
        return "vector"

    # 4. Analytical query when CSV data exists → DuckDB
    if summary_hits:
        if duckdb_meta and not doc_hits:
            return "duckdb"
        if doc_names:
            return "vector"

    # 5. Catch-all: DuckDB has data and no doc-only keywords → prefer DuckDB
    #    Handles vague queries like "what is the dataset about", "describe the data"
    if duckdb_meta and not doc_names:
        return "duckdb"
    if doc_names and not duckdb_meta:
        return "vector"

    if duckdb_meta and not doc_hits and words & _NO_DATA_TERMS:
        return "duckdb"

    return None  # let LLM decide


# ── Smart router wrapper (avoids monkey-patch recursion) ─────────────────────

class _SmartRouter:
    """Wraps RouterQueryEngine with heuristic pre-routing."""

    def __init__(self, llm_router, engine_map, duckdb_col_map, doc_names, duckdb_labels):
        self._llm_router = llm_router
        self._engine_map = engine_map
        self._duckdb_col_map = duckdb_col_map
        self._doc_names = doc_names
        self._duckdb_labels = duckdb_labels

    def query(self, query_str: str, **kwargs) -> str:
        route = _smart_route(
            query_str,
            duckdb_meta=self._duckdb_col_map,
            doc_names=self._doc_names,
            has_flipkart=True,
            duckdb_labels=self._duckdb_labels,
        )
        if route:
            return self._engine_map[route].custom_query(query_str)
        return str(self._llm_router.query(query_str, **kwargs))


# ── Router factory ────────────────────────────────────────────────────────────

def build_router(
    llm: LLM,
    duckdb_tables: list[str] | None = None,
    duckdb_labels: dict[str, str] | None = None,
    doc_names: list[str] | None = None,
    vector_collection_name: str | None = None,
) -> RouterQueryEngine:
    tools: list[QueryEngineTool] = []

    # ── Databricks (Flipkart) ─────────────────────────────────────────────
    flipkart_schema = get_flipkart_schema()
    db_engine = build_databricks_engine(llm)
    tools.append(QueryEngineTool.from_defaults(
        query_engine=db_engine,
        name="flipkart_databricks",
        description=(
            "Contains ONLY Flipkart India e-commerce product listings in Databricks. "
            f"Schema: {flipkart_schema}. "
            "Use ONLY for Flipkart product questions."
        ),
    ))

    # ── DuckDB (uploaded CSVs / Excel) ────────────────────────────────────
    duckdb_labels = duckdb_labels or {}
    tables = duckdb_tables if duckdb_tables is not None else list_duckdb_tables()
    all_columns = get_all_columns()  # {table: [cols]}
    duckdb_col_map = {t: all_columns.get(t, []) for t in tables}

    if tables:
        schemas = "\n\n".join(get_table_schema(t) for t in tables)
        duckdb_engine = build_duckdb_engine(llm, schemas=schemas, tables=tables)
        duckdb_desc = (
            f"Contains user-uploaded tabular files: {', '.join(tables)}.\n"
            f"Schemas:\n{schemas}\n"
            "Use for ANY analytical or data question about these tables."
        )
    else:
        duckdb_engine = _NoDataEngine(
            message="No CSV/Excel files uploaded yet. Please upload a file in the sidebar."
        )
        duckdb_desc = "Uploaded CSV/Excel data (none loaded yet)."

    tools.append(QueryEngineTool.from_defaults(
        query_engine=duckdb_engine,
        name="uploaded_csv_duckdb",
        description=duckdb_desc,
    ))

    # ── ChromaDB (uploaded PDFs / text) ──────────────────────────────────
    doc_names = doc_names if doc_names is not None else list_indexed_doc_names(
        collection_name=vector_collection_name
    )
    if doc_names:
        vec_inner = build_vector_engine(collection_name=vector_collection_name)
        vec_engine = _VectorEngineAdapter(wrapped_engine=vec_inner)
        vec_desc = (
            f"Contains full text of uploaded documents: {', '.join(doc_names)}. "
            "Use for questions about policies, rules, regulations, procedures, "
            "or any content from these documents."
        )
    else:
        vec_engine = _NoDataEngine(
            message="No documents indexed yet. Please upload a PDF or text file."
        )
        vec_desc = "Uploaded PDF/text documents (none indexed yet)."

    tools.append(QueryEngineTool.from_defaults(
        query_engine=vec_engine,
        name="document_vector_search",
        description=vec_desc,
    ))

    mcp_engine = _MCPFetchEngine(llm=llm)
    tools.append(QueryEngineTool.from_defaults(
        query_engine=mcp_engine,
        name="web_mcp_fetch",
        description=(
            "Fetches and reads web pages through an MCP fetch server. "
            "Use when the question contains a URL or asks to summarize, inspect, "
            "or extract information from a web page."
        ),
    ))

    # Build name → engine map for heuristic bypass
    _engine_map = {
        "duckdb":     duckdb_engine,
        "vector":     vec_engine,
        "databricks": db_engine,
        "mcp":        mcp_engine,
    }
    selector = _RobustSelector(llm=llm)
    llm_router = RouterQueryEngine(
        selector=selector,
        query_engine_tools=tools,
        verbose=False,
    )

    return _SmartRouter(
        llm_router=llm_router,
        engine_map=_engine_map,
        duckdb_col_map=duckdb_col_map,
        doc_names=doc_names,
        duckdb_labels=duckdb_labels,
    )


def build_router_from_params(
    llm: LLM,
    duckdb_table_names: list[str],
    duckdb_table_schemas: dict[str, str],
    indexed_doc_names: list[str],
    vector_collection_name: str,
) -> RouterQueryEngine:
    """Build a router from explicit parameters for MCP tool usage."""
    tools: list[QueryEngineTool] = []
    duckdb_labels = {}
    duckdb_col_map = {}

    # Databricks (always available)
    flipkart_schema = get_flipkart_schema()
    db_engine = build_databricks_engine(llm)
    tools.append(QueryEngineTool.from_defaults(
        query_engine=db_engine,
        name="flipkart_databricks",
        description=(
            "Contains ONLY Flipkart India e-commerce product listings in Databricks. "
            f"Schema: {flipkart_schema}. "
            "Use ONLY for Flipkart product questions."
        ),
    ))

    # DuckDB (from explicit params)
    for table_name in duckdb_table_names:
        schema = duckdb_table_schemas.get(table_name, "")
        if not schema:
            schema = f"Table: {table_name}\nColumns: (unknown)"
        duckdb_labels[table_name] = table_name
        duckdb_col_map[table_name] = []

    if duckdb_table_names:
        schemas_text = "\n\n".join(duckdb_table_schemas.get(t, f"Table: {t}") for t in duckdb_table_names)
        duckdb_engine = build_duckdb_engine(llm, schemas=schemas_text, tables=duckdb_table_names)
        duckdb_desc = (
            f"Contains user-uploaded tabular files: {', '.join(duckdb_table_names)}.\n"
            f"Schemas:\n{schemas_text}\n"
            "Use for ANY analytical or data question about these tables."
        )
    else:
        duckdb_engine = _NoDataEngine(
            message="No CSV/Excel files uploaded yet. Please upload a file."
        )
        duckdb_desc = "Uploaded CSV/Excel data (none loaded yet)."

    tools.append(QueryEngineTool.from_defaults(
        query_engine=duckdb_engine,
        name="uploaded_csv_duckdb",
        description=duckdb_desc,
    ))

    # Vector (from explicit params)
    if indexed_doc_names:
        vec_inner = build_vector_engine(collection_name=vector_collection_name)
        vec_engine = _VectorEngineAdapter(wrapped_engine=vec_inner)
        vec_desc = (
            f"Contains full text of uploaded documents: {', '.join(indexed_doc_names)}. "
            "Use for questions about policies, rules, regulations, procedures."
        )
    else:
        vec_engine = _NoDataEngine(message="No documents indexed yet.")
        vec_desc = "Uploaded PDF/text documents (none indexed yet)."

    tools.append(QueryEngineTool.from_defaults(
        query_engine=vec_engine,
        name="document_vector_search",
        description=vec_desc,
    ))

    # MCP
    mcp_engine = _MCPFetchEngine(llm=llm)
    tools.append(QueryEngineTool.from_defaults(
        query_engine=mcp_engine,
        name="web_mcp_fetch",
        description="Fetches web pages. Use for URLs.",
    ))

    _engine_map = {
        "duckdb": duckdb_engine,
        "vector": vec_engine,
        "databricks": db_engine,
        "mcp": mcp_engine,
    }
    selector = _RobustSelector(llm=llm)
    llm_router = RouterQueryEngine(
        selector=selector,
        query_engine_tools=tools,
        verbose=False,
    )

    return _SmartRouter(
        llm_router=llm_router,
        engine_map=_engine_map,
        duckdb_col_map=duckdb_col_map,
        doc_names=indexed_doc_names,
        duckdb_labels=duckdb_labels,
    )
