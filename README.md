<p align="center">
  <h1 align="center">🧞 Genie</h1>
  <p align="center">Multi-source natural language data assistant with MCP support</p>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#usage">Usage</a> •
  <a href="#mcp-server">MCP Server</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#configuration">Configuration</a>
</p>

---

## Features

- **Natural Language Q&A** — Ask questions in plain English, Genie routes to the right data source
- **CSV / Excel Query** — Upload tabular files and query them via DuckDB + LLM-generated SQL
- **PDF / Document Q&A** — Index PDFs in ChromaDB and ask questions via vector search
- **Web Fetch & Summarize** — Fetch live web pages and summarize with LLM
- **MCP Server** — Expose all capabilities as MCP tools for Claude Desktop, Cursor, etc.
- **Auto-Routing** — Smart heuristic + LLM fallback picks the best data source automatically
- **Session Isolation** — Unique session IDs prevent cross-user data leakage

---

## Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) running locally with a model pulled (e.g., `llama3`)

### Installation

```bash
# Clone the repo
git clone https://github.com/your-username/genie.git
cd genie

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your settings (see Configuration section)

# Start Ollama (if not running)
ollama serve
ollama pull llama3
ollama pull nomic-embed-text
```

### Run the Web App

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## Usage

### Web App

1. **Upload CSV** — Use the sidebar to upload CSV/Excel files
2. **Upload PDF** — Upload PDF or text documents
3. **Ask questions** — Type in the chat, e.g.:
   - *"What is the average rating?"*
   - *"Show me the top 10 rows"*
   - *"Summarize this dataset"*
   - *"Fetch and summarize https://example.com"*
4. **Workspace Insights** — View row counts, columns, and sample data after upload

### MCP Client

Connect to Claude Desktop, Cursor, or any MCP-compatible client:

1. Add to your Claude Desktop config:
   ```json
   {
     "mcpServers": {
       "genie": {
         "command": "python",
         "args": ["-m", "core.mcp_server"],
         "env": {"PYTHONPATH": "."}
       }
     }
   }
   ```

2. Restart Claude Desktop

3. Upload files and ask questions naturally:
   - *"Upload this CSV and tell me the average price"*
   - *"What is this PDF about?"*
   - *"Summarize https://example.com"*

---

## MCP Server

Genie includes a full MCP server with **12 tools**:

| Tool | Description |
|------|-------------|
| `summarize_url` | Fetch a URL + summarize with LLM in one call |
| `query_csv` | Upload CSV + ask a question in one call |
| `query_pdf` | Upload PDF + ask a question in one call |
| `ask` | Auto-route question to the best data source |
| `fetch` | Fetch raw web page content |
| `summarize` | Summarize arbitrary text |
| `upload_csv` | Upload CSV to DuckDB |
| `upload_pdf` | Upload PDF to ChromaDB |
| `list_sources` | List all available data sources |
| `ask_genie` | Query with explicit parameters |
| `reset_mcp_data` | Clear all MCP-managed data |

Run the server standalone:

```bash
python -m core.mcp_server
```

---

## Architecture

```
                  ┌─────────────────────┐
                  │     Streamlit UI     │
                  │       app.py         │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │    core/router.py    │
                  │    _SmartRouter      │
                  │                     │
                  │  _smart_route()      │ ← Heuristic routing
                  │  _RobustSelector()   │ ← LLM fallback
                  └──────────┬───────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌────────────────┐   ┌──────────────┐   ┌────────────────┐
│ DuckDB Engine   │   │ Databricks   │   │ ChromaDB       │
│ (CSV/Excel SQL) │   │ (Flipkart)   │   │ (PDF Q&A)      │
└────────────────┘   └──────────────┘   └────────────────┘
         ▼                   ▼                   ▼
    ┌─────────┐        ┌────────────┐       ┌─────────┐
    │  DuckDB  │        │ Databricks │       │ ChromaDB│
    │  (local) │        │  (cloud)   │       │ (local) │
    └─────────┘        └────────────┘       └─────────┘

┌───────────────────────────────────────────────────────────┐
│                  MCP Server (optional)                     │
│             core/mcp_server.py + mcp_client.py             │
│        ┌───────────────┬───────────────┬──────────────┐    │
│        │ Claude        │ Cursor        │ Python MCP   │    │
│        │ Desktop       │               │ Client       │    │
│        └───────────────┴───────────────┴──────────────┘    │
└───────────────────────────────────────────────────────────┘
```

The system uses a **two-layer routing** strategy:
1. **Heuristic pre-routing** (`_smart_route`): Fast keyword matching against 7 categories
2. **LLM fallback** (`_RobustSelector`): When heuristic is inconclusive, the LLM decides

---

## Configuration

Copy `.env.example` to `.env` and configure:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_MODEL` | `llama3` | Ollama model for LLM |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama model for embeddings |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `CHROMADB_PATH` | `./data/chromadb` | ChromaDB storage path |
| `UPLOAD_DIR` | `./data/uploads` | Uploaded file storage |
| `DATABRICKS_*` | — | Optional: Databricks connection for Flipkart data |

---

## Project Structure

```
genie/
├── app.py                    # Streamlit web UI
├── core/
│   ├── __init__.py            # Package marker
│   ├── llm_setup.py           # Ollama LLM configuration
│   ├── duckdb_engine.py       # CSV/Excel query engine
│   ├── databricks_engine.py   # Flipkart data engine
│   ├── vector_engine.py       # PDF/text Q&A engine
│   ├── router.py              # Query routing engine
│   ├── mcp_server.py          # MCP server (12 tools)
│   └── mcp_client.py          # Persistent MCP client
├── requirements.txt           # Python dependencies
├── .env.example               # Environment template
├── .gitignore
├── LICENSE                    # MIT License
└── README.md                  # This file
```

---

## License

[MIT](LICENSE)

---

## Built With

- [LlamaIndex](https://www.llamaindex.ai/) — RAG framework
- [Ollama](https://ollama.ai/) — Local LLM
- [Streamlit](https://streamlit.io/) — Web UI
- [DuckDB](https://duckdb.org/) — Embedded SQL database
- [ChromaDB](https://www.trychroma.com/) — Vector database
- [MCP](https://modelcontextprotocol.io/) — Model Context Protocol
