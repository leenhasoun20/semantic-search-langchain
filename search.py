from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


INDEX_PATH = Path("data/faiss_index")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3


def create_embedding_model() -> HuggingFaceEmbeddings:
    """Create the same embedding model used to build the index."""

    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )


def load_vector_store() -> FAISS:
    """Load the saved FAISS vector index."""

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"FAISS index was not found at: {INDEX_PATH.resolve()}\n"
            "Run build_index.py first."
        )

    embeddings = create_embedding_model()

    vector_store = FAISS.load_local(
        folder_path=str(INDEX_PATH),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )

    return vector_store


def display_results(results: list[tuple], query: str) -> None:
    """Display retrieved chunks and their metadata."""

    print()
    print("=" * 80)
    print(f"SEARCH QUERY: {query}")
    print("=" * 80)

    if not results:
        print("No relevant results were found.")
        return

    for rank, (document, score) in enumerate(results, start=1):
        title = document.metadata.get("title", "Unknown title")
        source = document.metadata.get("source", "Unknown source")
        chunk_index = document.metadata.get(
            "chunk_index",
            "Unknown",
        )

        print()
        print(f"RESULT {rank}")
        print("-" * 80)
        print(f"Title: {title}")
        print(f"Chunk index: {chunk_index}")
        print(f"Distance score: {score:.4f}")
        print(f"Source: {source}")
        print()
        print(document.page_content)
        print("-" * 80)

    print()
    print(
        "Note: a lower distance score means the result is "
        "more similar to the query."
    )


def main() -> None:
    """Run an interactive semantic search in the terminal."""

    print("=" * 80)
    print("HUMAN RIGHTS SEMANTIC SEARCH ENGINE")
    print("=" * 80)
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Number of results: {TOP_K}")
    print()
    print("Loading the FAISS index...")

    vector_store = load_vector_store()

    print("Search engine is ready.")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        print()
        query = input("Enter your search query: ").strip()

        if query.lower() in {"exit", "quit"}:
            print("Search engine stopped.")
            break

        if not query:
            print("Please enter a valid query.")
            continue

        results = vector_store.similarity_search_with_score(
            query=query,
            k=TOP_K,
        )

        display_results(
            results=results,
            query=query,
        )


if __name__ == "__main__":
    main()