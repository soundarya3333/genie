import asyncio
import os
import re
import shlex
import subprocess
import threading
import httpx
from typing import Any, Optional
from html import unescape

_URL_RE = re.compile(r"https?://[^\s<>\]\)\"']+", re.IGNORECASE)


def extract_url(text: str) -> str | None:
    match = _URL_RE.search(text or "")
    if not match:
        return None
    return match.group(0).rstrip(".,;:")


def has_url(text: str) -> bool:
    return extract_url(text) is not None


def _split_args(value: str) -> list[str]:
    if not value:
        return []
    return shlex.split(value)


def _default_server_args() -> str:
    return "-m core.mcp_server"


def _resolve_server_args() -> list[str]:
    raw = (os.getenv("MCP_SERVER_ARGS") or "").strip()
    if not raw:
        return _split_args(_default_server_args())

    # Prefer the repo-local MCP server when an older fetch-only default is still set.
    legacy_targets = {"-m mcp_server_fetch", "python -m mcp_server_fetch"}
    if raw in legacy_targets or "mcp_server_fetch" in raw:
        return _split_args(_default_server_args())

    return _split_args(raw)


def _fetch_direct(url: str, max_length: int = 3000) -> str:
    """Fast direct fetch without MCP - uses httpx."""
    try:
        # Avoid markdownify for HTML->MD conversion due to catastrophic backtracking hangs
        md = None

        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            html = resp.text

            if md:
                text = md(html)
            else:
                # Simple HTML strip
                import re as re2
                text = re2.sub(r'<script[^>]*>.*?</script>', '', html, flags=re2.IGNORECASE | re2.DOTALL)
                text = re2.sub(r'<style[^>]*>.*?</style>', '', text, flags=re2.IGNORECASE | re2.DOTALL)
                text = re2.sub(r'<[^>]+>', '', text)
                text = unescape(text)

            text = ' '.join(text.split())
            if len(text) > max_length:
                text = text[:max_length] + "..."
            return text
    except Exception as e:
        return f"Direct fetch error: {e}"


class _PersistentMCPClient:
    """Keeps one MCP stdio session alive for repeated tool calls."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session = None
        self._stdio_ctx = None
        self._session_ctx = None
        self._server_process = None
        self._lock = threading.Lock()

    def start(self) -> subprocess.Popen | None:
        with self._lock:
            if self._loop and self._thread and self._thread.is_alive():
                return self._server_process

            ready = threading.Event()
            error_holder: dict[str, Exception] = {}

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                try:
                    loop.run_until_complete(self._async_start())
                except Exception as exc:
                    error_holder["error"] = exc
                    ready.set()
                    return
                ready.set()
                loop.run_forever()

            self._thread = threading.Thread(
                target=_runner,
                name="persistent-mcp-client",
                daemon=True,
            )
            self._thread.start()
            ready.wait(timeout=15)

            if "error" in error_holder:
                raise error_holder["error"]
            return self._server_process

    async def _async_start(self) -> None:
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        command = os.getenv("MCP_SERVER_COMMAND", "python").strip()
        args = _resolve_server_args()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = env.get("PYTHONIOENCODING", "utf-8")
        server_params = StdioServerParameters(command=command, args=args, env=env)

        self._stdio_ctx = stdio_client(server_params)
        read, write = await self._stdio_ctx.__aenter__()
        self._session_ctx = ClientSession(read, write)
        self._session = await self._session_ctx.__aenter__()
        await self._session.initialize()
        self._server_process = getattr(write, "process", None) or getattr(read, "process", None)

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        self.start()
        if not self._loop:
            raise RuntimeError("MCP event loop did not start.")
        future = asyncio.run_coroutine_threadsafe(
            self._async_call_tool(tool_name, arguments),
            self._loop,
        )
        result = future.result(timeout=30)
        return _stringify_mcp_result(result).strip()

    async def _async_call_tool(self, tool_name: str, arguments: dict[str, Any]):
        if self._session is None:
            raise RuntimeError("MCP session is not initialized.")
        return await self._session.call_tool(tool_name, arguments)

    def list_tools(self) -> list[str]:
        self.start()
        if not self._loop:
            raise RuntimeError("MCP event loop did not start.")
        future = asyncio.run_coroutine_threadsafe(self._async_list_tools(), self._loop)
        result = future.result(timeout=15)
        return [tool.name for tool in getattr(result, "tools", [])]

    async def _async_list_tools(self):
        if self._session is None:
            raise RuntimeError("MCP session is not initialized.")
        return await self._session.list_tools()


_CLIENT = _PersistentMCPClient()


async def _fetch_mcp(url: str, max_length: int) -> str:
    """Compatibility wrapper for callers that still expect an async function."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    command = os.getenv("MCP_SERVER_COMMAND", "python").strip()
    args = _resolve_server_args()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = env.get("PYTHONIOENCODING", "utf-8")
    server_params = StdioServerParameters(command=command, args=args, env=env)

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("fetch", {"url": url, "max_length": max_length})
            return _stringify_mcp_result(result).strip()


def _stringify_mcp_result(result: Any) -> str:
    if result is None:
        return ""
    content = getattr(result, "content", None)
    if content:
        parts = []
        for item in content:
            text = getattr(item, "text", None)
            if text:
                parts.append(str(text))
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        if parts:
            return "\n\n".join(parts)
    return str(result)


def fetch_url_with_mcp(url: str, max_length: int | None = None, use_direct: bool = False) -> str:
    with open("mcp_debug.log", "a") as f:
        f.write(f"fetch_url_with_mcp started for {url}\n")
    max_length = max_length or int(os.getenv("MCP_FETCH_MAX_LENGTH", "3000"))

    if use_direct:
        with open("mcp_debug.log", "a") as f:
            f.write(f"using direct fetch for {url}\n")
        return _fetch_direct(url, max_length)

    try:
        with open("mcp_debug.log", "a") as f:
            f.write("calling persistent MCP fetch session\n")
        res = _CLIENT.call_tool("fetch", {"url": url, "max_length": max_length})
        with open("mcp_debug.log", "a") as f:
            f.write("persistent MCP fetch succeeded\n")
        return res
    except Exception as exc:
        with open("mcp_debug.log", "a") as f:
            f.write(f"persistent MCP fetch failed with {exc}, falling back to _fetch_direct\n")
        try:
            res = _fetch_direct(url, max_length)
            with open("mcp_debug.log", "a") as f:
                f.write(f"_fetch_direct fallback succeeded\n")
            return res
        except Exception as e2:
            with open("mcp_debug.log", "a") as f:
                f.write(f"_fetch_direct fallback also failed with {e2}\n")
            return f"MCP fetch error: {exc}"


def summarize_with_mcp(text: str, instruction: str) -> str:
    with open("mcp_debug.log", "a") as f:
        f.write("calling MCP summarize tool\n")
    try:
        return _CLIENT.call_tool("summarize", {"text": text, "instruction": instruction})
    except Exception as exc:
        with open("mcp_debug.log", "a") as f:
            f.write(f"MCP summarize failed with {exc}\n")
        return (
            "Summary tool was unavailable on the active MCP server. "
            "The server configuration may still be pointing at an older fetch-only backend."
        )


def list_mcp_tools() -> list[str]:
    return _CLIENT.list_tools()


def list_genie_sources_mcp(
    duckdb_table_names: list[str] | None = None,
    vector_collection: str | None = None,
) -> dict:
    """Call the list_genie_sources MCP tool."""
    _CLIENT.start()
    result = _CLIENT.call_tool(
        "list_genie_sources",
        {
            "duckdb_table_names": duckdb_table_names or [],
            "vector_collection": vector_collection,
        }
    )
    # Parse result if it's a string
    if isinstance(result, str):
        import json
        try:
            return json.loads(result)
        except:
            return {"raw": result}
    return result


def ask_genie_mcp(
    question: str,
    duckdb_table_names: Optional[list[str]] = None,
    duckdb_table_schemas: Optional[dict[str, str]] = None,
    indexed_doc_names: Optional[list[str]] = None,
    vector_collection_name: Optional[str] = None,
) -> dict:
    """Call the ask_genie MCP tool."""
    _CLIENT.start()
    result = _CLIENT.call_tool(
        "ask_genie",
        {
            "question": question,
            "duckdb_table_names": duckdb_table_names or [],
            "duckdb_table_schemas": duckdb_table_schemas or {},
            "indexed_doc_names": indexed_doc_names or [],
            "vector_collection_name": vector_collection_name,
        }
    )
    # Parse result if it's a string
    if isinstance(result, str):
        import json
        try:
            return json.loads(result)
        except:
            return {"answer": result, "source": "unknown"}
    return result


def ensure_mcp_server_started() -> subprocess.Popen | None:
    try:
        return _CLIENT.start()
    except Exception as exc:
        with open("mcp_debug.log", "a") as f:
            f.write(f"ensure_mcp_server_started failed with {exc}\n")
        return None
