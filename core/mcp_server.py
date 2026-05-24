import os
import re
import base64
import uuid
import tempfile
from html import unescape
from typing import Any, Optional

import httpx
from mcp.server.fastmcp import FastMCP

# Import router components
from .router import build_router_from_params, get_flipkart_schema
from .llm_setup import setup_llm
from .duckdb_engine import (
    list_duckdb_tables, get_table_profile, get_table_schema, 
    load_file_into_duckdb
)
from .vector_engine import list_indexed_doc_names, index_document


# In-memory state for MCP-managed files
_mcp_state = {
    "duckdb_tables": [],      # List of table names uploaded via MCP
    "duckdb_schemas": {},      # {table_name: schema}
    "indexed_docs": [],        # List of document names
    "vector_collection": f"mcp_docs_{uuid.uuid4().hex[:8]}",
}


server = FastMCP(
    name="genie-mcp-server",
    instructions=(
        "Genie - Multi-source data assistant. "
        "Upload CSV/Excel files, index PDFs, and query with natural language. "
        "Tools: upload_csv, upload_pdf, list_sources, ask, fetch, summarize"
    ),
)


def _strip_html(html: str) -> str:
    text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    text = unescape(text)
    return " ".join(text.split())


def _fetch_url_text(url: str, max_length: int = 3000) -> str:
    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        response = client.get(url)
        response.raise_for_status()
        text = _strip_html(response.text)
        if len(text) > max_length:
            return text[:max_length] + "..."
        return text


def _summarize_with_ollama(text: str, instruction: str) -> str:
    model = os.getenv("LLM_MODEL", "llama3")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    prompt = (
        "You are summarizing content for a data assistant.\n"
        f"Instruction: {instruction}\n\n"
        "Content:\n"
        f"{text}\n\n"
        "Return a concise, accurate answer."
    )

    with httpx.Client(timeout=60.0) as client:
        response = client.post(
            f"{base_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
            },
        )
        response.raise_for_status()
        data = response.json()
        return str(data.get("response", "")).strip()


@server.tool(description="Fetch readable text content from a web page.")
def fetch(url: str, max_length: int = 3000) -> str:
    return _fetch_url_text(url, max_length=max_length)


@server.tool(description="Summarize arbitrary text using the configured LLM.")
def summarize(text: str, instruction: str = "Summarize this content.") -> str:
    return _summarize_with_ollama(text, instruction)


@server.tool(description="Upload a CSV file and load it into DuckDB for querying")
def upload_csv(
    file_content: str,  # Base64 encoded CSV content
    file_name: str,
) -> dict[str, Any]:
    """
    Upload a CSV file to DuckDB for querying.
    
    Args:
        file_content: Base64-encoded CSV file content
        file_name: Name of the file (e.g., "data.csv")
    
    Returns:
        {
            "table_name": "Generated table name",
            "rows": row_count,
            "columns": ["col1", "col2", ...],
            "schema": "Table schema string"
        }
    """
    try:
        # Decode base64 content
        csv_data = base64.b64decode(file_content)
        
        # Generate table name
        base_name = file_name.rsplit(".", 1)[0].lower().replace(" ", "_").replace("-", "_")
        table_name = f"mcp_{uuid.uuid4().hex[:8]}_{base_name}"
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.csv', delete=False) as f:
            f.write(csv_data)
            temp_path = f.name
        
        # Load into DuckDB
        schema = load_file_into_duckdb(temp_path, table_name)
        
        # Get profile
        profile = get_table_profile(table_name)
        
        # Store in MCP state
        _mcp_state["duckdb_tables"].append(table_name)
        _mcp_state["duckdb_schemas"][table_name] = schema
        
        # Clean up temp file
        os.unlink(temp_path)
        
        return {
            "success": True,
            "table_name": table_name,
            "file_name": file_name,
            "rows": profile["rows"],
            "columns": [c["name"] for c in profile["columns"]],
            "schema": schema,
            "message": f"Loaded {file_name} with {profile['rows']} rows. Use table '{table_name}' in ask queries."
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": f"Failed to upload CSV: {e}"
        }


@server.tool(description="Upload a PDF file and index it for Q&A")
def upload_pdf(
    file_content: str,  # Base64 encoded PDF content
    file_name: str,
) -> dict[str, Any]:
    """
    Upload a PDF file and index it in ChromaDB for querying.
    
    Args:
        file_content: Base64-encoded PDF file content
        file_name: Name of the PDF file (e.g., "document.pdf")
    
    Returns:
        {
            "document_name": "document name",
            "chunks": number_of_chunks,
            "message": "Success message"
        }
    """
    try:
        # Decode base64 content
        pdf_data = base64.b64decode(file_content)
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.pdf', delete=False) as f:
            f.write(pdf_data)
            temp_path = f.name
        
        # Index in ChromaDB
        doc_name = file_name
        chunks = index_document(temp_path, doc_name, collection_name=_mcp_state["vector_collection"])
        
        # Store in MCP state
        if doc_name not in _mcp_state["indexed_docs"]:
            _mcp_state["indexed_docs"].append(doc_name)
        
        # Clean up
        os.unlink(temp_path)
        
        return {
            "success": True,
            "document_name": doc_name,
            "chunks": chunks,
            "message": f"Indexed {file_name} with {chunks} chunks. Ask questions about it!"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": f"Failed to upload PDF: {e}"
        }


@server.tool(description="List all available data sources (tables, documents, schemas)")
def list_sources() -> dict[str, Any]:
    """
    Returns all available data sources:
    - DuckDB tables (from MCP uploads + app)
    - Indexed PDFs (from MCP + app)
    - Databricks Flipkart data
    """
    # Get MCP-managed data
    mcp_tables = _mcp_state["duckdb_tables"]
    mcp_schemas = _mcp_state["duckdb_schemas"]
    mcp_docs = _mcp_state["indexed_docs"]
    
    # Also get app-managed data (if same database)
    all_tables = list_duckdb_tables()
    all_docs = list_indexed_doc_names(collection_name=_mcp_state["vector_collection"])
    
    # Combine, deduplicate
    tables = list(dict.fromkeys(mcp_tables + all_tables))
    docs = list(dict.fromkeys(mcp_docs + all_docs))
    
    table_info = []
    for t in tables:
        schema = mcp_schemas.get(t)
        if not schema:
            schema = get_table_schema(t)
        profile = get_table_profile(t)
        table_info.append({
            "name": t,
            "rows": profile["rows"],
            "columns": [c["name"] for c in profile["columns"]],
            "schema": schema,
        })
    
    return {
        "databricks": {
            "available": True,
            "schema": get_flipkart_schema(),
        },
        "duckdb": {
            "total_tables": len(tables),
            "mcp_tables": mcp_tables,
            "tables": table_info,
        },
        "vector": {
            "collection": _mcp_state["vector_collection"],
            "mcp_documents": mcp_docs,
            "all_documents": docs,
        },
        "ready_for_query": {
            "can_ask": len(tables) > 0 or len(docs) > 0,
            "table_count": len(tables),
            "doc_count": len(docs),
        }
    }


@server.tool(description="Ask a question about your data. Auto-routes to best source.")
def ask(
    question: str,
) -> dict[str, Any]:
    """
    Ask a question about your data. Automatically routes to the best data source.
    
    The tool will use all available data sources:
    - DuckDB tables (uploaded CSVs)
    - Indexed PDFs (uploaded documents)  
    - Databricks Flipkart data
    - Web fetch (if URL in question)
    
    Args:
        question: Your question in natural language
    
    Returns:
        {
            "answer": "Generated answer",
            "source": "databricks|duckdb|vector|mcp",
            "sql_used": "SQL query if applicable",
            "tables_used": ["table1", ...],
            "docs_used": ["doc1", ...],
        }
    """
    llm, _ = setup_llm()
    
    # Get all available data
    tables = list(dict.fromkeys(_mcp_state["duckdb_tables"] + list_duckdb_tables()))
    schemas = dict(_mcp_state["duckdb_schemas"])
    for t in list_duckdb_tables():
        if t not in schemas:
            schemas[t] = get_table_schema(t)
    
    docs = list(dict.fromkeys(_mcp_state["indexed_docs"] + 
                              list_indexed_doc_names(collection_name=_mcp_state["vector_collection"])))
    
    # Build router
    router = build_router_from_params(
        llm=llm,
        duckdb_table_names=tables,
        duckdb_table_schemas=schemas,
        indexed_doc_names=docs,
        vector_collection_name=_mcp_state["vector_collection"],
    )
    
    # Execute
    try:
        result = router.query(question)
        
        # Parse result
        source = "unknown"
        if "**[DuckDB]**" in result:
            source = "duckdb"
        elif "**[Vector" in result:
            source = "vector"
        elif "**[Databricks]**" in result:
            source = "databricks"
        elif "**[MCP Fetch]**" in result:
            source = "mcp"
        
        sql_used = ""
        if "*SQL used:*" in result:
            sql_match = re.search(r"\*SQL used:\*\s*`([^`]+)`", result)
            if sql_match:
                sql_used = sql_match.group(1)
        
        return {
            "answer": result,
            "source": source,
            "sql_used": sql_used,
            "tables_used": tables,
            "documents_used": docs,
            "vector_collection": _mcp_state["vector_collection"],
        }
    except Exception as e:
        return {
            "answer": f"Error: {e}",
            "source": "error",
            "sql_used": "",
            "tables_used": tables,
            "documents_used": docs,
            "error": str(e)
        }


# ── High-level convenience tools (one-step operations) ────────────────────

@server.tool(description="Fetch a web page AND summarize it in one step using LLM.")
def summarize_url(
    url: str,
    instruction: str = "Summarize the key points concisely.",
) -> str:
    """
    Fetch a web page and summarize it with the LLM in one call.
    
    Args:
        url: The full URL to fetch (e.g., "https://example.com")
        instruction: What kind of summary (default: "Summarize the key points")
    
    Returns:
        Plain-text summary of the web page content.
    """
    content = _fetch_url_text(url)
    return _summarize_with_ollama(content, instruction)


@server.tool(description="Upload a CSV file AND ask a question about it in one step.")
def query_csv(
    file_content: str,
    file_name: str,
    question: str,
) -> dict[str, Any]:
    """
    Upload a CSV to DuckDB and immediately ask a question.
    
    Args:
        file_content: Base64-encoded CSV content
        file_name: Name of the file (e.g., "data.csv")
        question: Your question in natural language, e.g. "What is the average of Price?"
    
    Returns:
        {
            "upload": {success, table_name, rows, columns},
            "query":  {answer, source, sql_used}
        }
    """
    upload_result = upload_csv(file_content, file_name)
    if not upload_result.get("success"):
        return {"upload": upload_result, "query": {"error": "Upload failed", "detail": upload_result.get("error")}}
    query_result = ask(question)
    return {"upload": upload_result, "query": query_result}


@server.tool(description="Upload a PDF file AND ask a question about it in one step.")
def query_pdf(
    file_content: str,
    file_name: str,
    question: str,
) -> dict[str, Any]:
    """
    Upload a PDF to ChromaDB and immediately ask a question.
    
    Args:
        file_content: Base64-encoded PDF content
        file_name: Name of the file (e.g., "document.pdf")
        question: Your question in natural language, e.g. "What is this document about?"
    
    Returns:
        {
            "upload": {success, document_name, chunks},
            "query":  {answer, source}
        }
    """
    upload_result = upload_pdf(file_content, file_name)
    if not upload_result.get("success"):
        return {"upload": upload_result, "query": {"error": "Upload failed", "detail": upload_result.get("error")}}
    query_result = ask(question)
    return {"upload": upload_result, "query": query_result}


# Alias for backward compatibility
@server.tool(description="[DEPRECATED: Use list_sources instead]")
def list_genie_sources(
    duckdb_table_names: list[str] | None = None,
    vector_collection: str | None = None,
) -> dict[str, Any]:
    return list_sources()


@server.tool(description="Reset all MCP-managed data sources")
def reset_mcp_data() -> dict[str, Any]:
    """Reset all data uploaded via this MCP server."""
    _mcp_state["duckdb_tables"] = []
    _mcp_state["duckdb_schemas"] = {}
    _mcp_state["indexed_docs"] = []
    _mcp_state["vector_collection"] = f"mcp_docs_{uuid.uuid4().hex[:8]}"
    return {"success": True, "message": "MCP data reset. Databricks and app data still available."}


@server.tool(description="Ask Genie a question about your data")  
def ask_genie(
    question: str,
    duckdb_table_names: Optional[list[str]] = None,
    duckdb_table_schemas: Optional[dict[str, str]] = None,
    indexed_doc_names: Optional[list[str]] = None,
    vector_collection_name: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute a question through Genie's full routing pipeline.
    
    Args:
        question: The user's question
        duckdb_table_names: List of DuckDB table names to use
        duckdb_table_schemas: Dict mapping table name to schema string
        indexed_doc_names: List of indexed document names
        vector_collection_name: ChromaDB collection name
        
    Returns:
        {
            "answer": "Generated answer",
            "source": "databricks|duckdb|vector|mcp",
            "sql_used": "SQL query if applicable",
            "route_reason": "Why this source was chosen"
        }
    """
    llm, _ = setup_llm()

    # Fill defaults
    if duckdb_table_names is None:
        duckdb_table_names = []
    if duckdb_table_schemas is None:
        duckdb_table_schemas = {}
    if indexed_doc_names is None:
        indexed_doc_names = []
    if vector_collection_name is None:
        vector_collection_name = "default"

    # Build router
    router = build_router_from_params(
        llm=llm,
        duckdb_table_names=duckdb_table_names,
        duckdb_table_schemas=duckdb_table_schemas,
        indexed_doc_names=indexed_doc_names,
        vector_collection_name=vector_collection_name,
    )

    # Execute
    try:
        result = router.query(question)
        # Parse result to extract source
        source = "unknown"
        if "**[DuckDB]**" in result:
            source = "duckdb"
        elif "**[Vector" in result:
            source = "vector"
        elif "**[Databricks]**" in result:
            source = "databricks"
        elif "**[MCP Fetch]**" in result:
            source = "mcp"

        sql_used = ""
        if "*SQL used:*" in result:
            import re
            sql_match = re.search(r"\*SQL used:\*\s*`([^`]+)`", result)
            if sql_match:
                sql_used = sql_match.group(1)

        return {
            "answer": result,
            "source": source,
            "sql_used": sql_used,
            "route_reason": "Executed via Genie router"  # Could extract more detail
        }
    except Exception as e:
        return {
            "answer": f"Error executing query: {e}",
            "source": "error",
            "sql_used": "",
            "route_reason": str(e)
        }


if __name__ == "__main__":
    server.run(transport="stdio")
