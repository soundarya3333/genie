from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import Settings
import os


def setup_llm():
    model = os.getenv("LLM_MODEL", "llama3")
    embed_model = os.getenv("EMBED_MODEL", "nomic-embed-text")
    ollama_base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    llm = Ollama(model=model, base_url=ollama_base, request_timeout=180.0)
    embed = OllamaEmbedding(model_name=embed_model, base_url=ollama_base)

    Settings.llm = llm
    Settings.embed_model = embed

    return llm, embed
