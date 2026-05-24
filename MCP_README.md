# Genie MCP Server

Connect Genie to Claude Desktop, Cursor, or any MCP-compatible client!

## Quick Start

### Option 1: Claude Desktop

1. Open Claude Desktop settings
2. Go to Developer → Edit Config
3. Add the genie MCP server:

```json
{
  "mcpServers": {
    "genie": {
      "command": "python",
      "args": ["-m", "core.mcp_server"],
      "env": {
        "PYTHONPATH": "C:\\Users\\abira\\OneDrive\\Documents\\genie"
      }
    }
  }
}
```

(Adjust path to your genie folder)

### Option 2: Run Standalone

```bash
cd genie
python -m core.mcp_server
```

---

## Available Tools

### 1. `upload_csv`
Upload a CSV file for querying.

```python
# Base64 encode your CSV first!
import base64
with open("data.csv", "r") as f:
    csv_b64 = base64.b64encode(f.read()).decode()

# Then call:
result = upload_csv(
    file_content=csv_b64,
    file_name="data.csv"
)
```

### 2. `upload_pdf`
Upload and index a PDF for Q&A.

```python
import base64
with open("doc.pdf", "rb") as f:
    pdf_b64 = base64.b64encode(f.read()).decode()

result = upload_pdf(
    file_content=pdf_b64,
    file_name="doc.pdf"
)
```

### 3. `list_sources`
See all available data sources.

```python
sources = list_sources()
# Returns: {databricks: {...}, duckdb: {tables: [...]}, vector: {documents: [...]}}
```

### 4. `ask`
Ask questions about your data!

```python
result = ask(
    question="What is the average rating?"
)
# Returns: {answer: "...", source: "duckdb", sql_used: "..."}
```

### 5. `fetch`
Fetch web pages.

```python
content = fetch(url="https://example.com", max_length=3000)
```

### 6. `summarize`
Summarize text with Ollama.

```python
summary = summarize(
    text="Long article content...",
    instruction="Summarize key points"
)
```

### 7. `reset_mcp_data`
Clear all MCP-uploaded data.

```python
result = reset_mcp_data()
```

---

## Example Conversation with Claude

```
You: Upload this CSV file for me
Claude: [calls upload_csv with base64 encoded file]

You: What insights can you give me from this data?
Claude: [calls ask with the question]

You: Also fetch the latest prices from this URL
Claude: [calls fetch with the URL]

You: Summarize this PDF
Claude: [calls upload_pdf, then asks about it]
```

---

## Environment Variables

Create a `.env` file (already in project):

```
# LLM
LLM_MODEL=llama3
OLLAMA_BASE_URL=http://localhost:11434

# Databricks (if using Flipkart data)
DATABRICKS_SERVER_HOSTNAME=...
DATABRICKS_HTTP_PATH=...
DATABRICKS_TOKEN=...

# Paths
CHROMADB_PATH=./data/chromadb
UPLOAD_DIR=./data/uploads
```

---

## Features

| Feature | Description |
|---------|-------------|
| CSV Upload | Load CSVs into DuckDB |
| PDF Upload | Index PDFs in ChromaDB |
| Natural Language | Ask questions in plain English |
| Auto-Routing | Router picks best data source |
| Web Fetch | Get web page content |
| Summarization | Summarize with Ollama |

---

## How It Works

```
Claude Desktop                      Genie MCP Server
     │                                     │
     ├─► upload_csv (base64) ──────────►  │ Load to DuckDB
     │                                     │
     ├─► upload_pdf (base64) ──────────►  │ Index in ChromaDB  
     │                                     │
     ├─► ask ("avg price?") ───────────►  │ Router picks source
     │                                     │      │
     │                                     │      ├─► DuckDB (CSV)
     │                                     │      ├─► ChromaDB (PDF)
     │                                     │      ├─► Databricks
     │                                     │      ├─► Web Fetch
     │                                     │      │
     │◄────────────────────────────────────┘
     │
     Show answer to user
```

---

## Troubleshooting

### "MCP server not found"
- Make sure PYTHONPATH includes the genie folder
- Check the path in your Claude config

### "Ollama not found"
- Make sure Ollama is running: `ollama serve`
- Check OLLAMA_BASE_URL in .env

### "Databricks connection failed"
- That's OK! Flipkart data is optional
- You can still use uploaded CSVs and PDFs

---

## Files

| File | Purpose |
|------|---------|
| `core/mcp_server.py` | Main MCP server |
| `core/mcp_client.py` | Client for Python |
| `genie_mcp_config.json` | Claude Desktop config template |
| `app.py` | Streamlit web UI |