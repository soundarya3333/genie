import os
from pathlib import Path
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Document
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.node_parser import SentenceSplitter
import PyPDF2


CHROMA_PATH = os.getenv("CHROMADB_PATH", "./data/chromadb")
COLLECTION_NAME = "genie_docs"


def _get_chroma_collection(collection_name: str | None = None):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client, client.get_or_create_collection(collection_name or COLLECTION_NAME)


def extract_text_from_pdf(file_path: str) -> str:
    text = []
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
    return "\n\n".join(text)


def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def index_document(file_path: str, filename: str, collection_name: str | None = None) -> int:
    """Index a document into ChromaDB. Returns number of chunks added."""
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif ext in (".txt", ".md"):
        text = extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported document type: {ext}")

    doc = Document(text=text, metadata={"source": filename})
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents([doc])

    client, collection = _get_chroma_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_ctx = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(nodes, storage_context=storage_ctx)

    return len(nodes)


def build_vector_engine(embed_model=None, collection_name: str | None = None) -> BaseQueryEngine:
    client, collection = _get_chroma_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_ctx = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store, storage_context=storage_ctx
    )
    engine = index.as_query_engine(similarity_top_k=4)
    return _WrappedVectorEngine(engine)


class _WrappedVectorEngine:
    """Thin wrapper that tags responses with the source label."""

    def __init__(self, engine: BaseQueryEngine):
        self._engine = engine

    def query(self, query_str: str):
        response = self._engine.query(query_str)
        sources = set()
        if hasattr(response, "source_nodes"):
            for node in response.source_nodes:
                src = node.metadata.get("source", "")
                if src:
                    sources.add(src)
        src_str = ", ".join(sorted(sources)) if sources else "uploaded documents"
        return f"**[Vector / {src_str}]**\n\n{response}"

    def custom_query(self, query_str: str) -> str:
        return self.query(query_str)


def has_indexed_docs(collection_name: str | None = None) -> bool:
    try:
        _, col = _get_chroma_collection(collection_name)
        return col.count() > 0
    except Exception:
        return False


def list_indexed_doc_names(collection_name: str | None = None) -> list[str]:
    """Return unique source filenames stored in ChromaDB metadata."""
    try:
        _, col = _get_chroma_collection(collection_name)
        results = col.get(include=["metadatas"])
        names = set()
        for meta in results.get("metadatas", []):
            src = (meta or {}).get("source", "")
            if src:
                names.add(src)
        return sorted(names)
    except Exception:
        return []
