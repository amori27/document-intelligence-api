from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Document Intelligence API"
    app_version: str = "1.0.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    chroma_persist_dir: str = "./chroma_data"
    embedding_model: str = "default"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_document_size_mb: int = 10
    max_chunks_per_document: int = 500

    model_config = {"env_prefix": "DOC_", "frozen": True}


settings = Settings()
