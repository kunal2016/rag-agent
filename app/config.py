from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "openai"          # "openai" or "ollama"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    ollama_model: str = "llama3.1:8b"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    vector_store: str = "chroma"          # "chroma" or "pgvector"
    pg_conn: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"
    chroma_dir: str = "./chroma_db"


settings = Settings()


def get_llm():
    """Provider-agnostic chat model. Temperature 0 for deterministic tool use."""
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=settings.ollama_model, temperature=0)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=0,
        api_key=settings.openai_api_key,
    )
