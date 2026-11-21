from langchain_huggingface import HuggingFaceEmbeddings
from app.config import settings


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=settings.embed_model)


def get_vectorstore():
    emb = get_embeddings()
    if settings.vector_store == "pgvector":
        from langchain_postgres import PGVector
        return PGVector(
            embeddings=emb,
            collection_name="docs",
            connection=settings.pg_conn,
            use_jsonb=True,
        )
    from langchain_chroma import Chroma
    return Chroma(
        collection_name="docs",
        embedding_function=emb,
        persist_directory=settings.chroma_dir,
    )
