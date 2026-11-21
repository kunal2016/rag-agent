from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.vectorstore import get_vectorstore


def build_index(data_dir: str = "data") -> int:
    """Load .md docs -> chunk (keeps metadata['source']) -> embed -> store."""
    docs = DirectoryLoader(
        data_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    ).load()
    if not docs:
        return 0
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=120
    ).split_documents(docs)
    store = get_vectorstore()
    store.add_documents(chunks)
    return len(chunks)


if __name__ == "__main__":
    print("Indexed", build_index(), "chunks")
