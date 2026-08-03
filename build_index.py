from pathlib import Path
import json

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


CHUNKS_PATH = Path("data/processed_chunks.jsonl")
INDEX_PATH = Path("data/faiss_index")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks() -> list[Document]:
    """Load saved chunks as LangChain Document objects."""

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Chunks file not found at: {CHUNKS_PATH.resolve()}\n"
            "Run create_chunks.py first."
        )

    chunks: list[Document] = []

    with CHUNKS_PATH.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            text = str(record.get("text", "")).strip()
            metadata = record.get("metadata", {})

            if not text:
                print(
                    f"Skipping line {line_number}: "
                    "chunk text is empty."
                )
                continue

            if not isinstance(metadata, dict):
                metadata = {}

            chunk = Document(
                page_content=text,
                metadata=metadata,
            )

            chunks.append(chunk)

    return chunks


def create_embedding_model() -> HuggingFaceEmbeddings:
    """Create the local Hugging Face embedding model."""

    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32,
        },
    )


def main() -> None:
    """Build and save the FAISS vector index."""

    print("=" * 70)
    print("BUILDING FAISS VECTOR INDEX")
    print("=" * 70)

    chunks = load_chunks()

    if not chunks:
        raise ValueError(
            "No chunks were loaded from processed_chunks.jsonl."
        )

    print(f"Loaded chunks: {len(chunks)}")
    print(f"Embedding model: {MODEL_NAME}")
    print()
    print(
        "Creating embeddings...\n"
        "The first run may take longer because the model "
        "must be downloaded."
    )

    embeddings = create_embedding_model()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    INDEX_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    vector_store.save_local(
        str(INDEX_PATH)
    )

    print()
    print("=" * 70)
    print("VECTOR INDEX CREATED SUCCESSFULLY")
    print("=" * 70)
    print(f"Indexed chunks: {len(chunks)}")
    print(f"Saved to: {INDEX_PATH.resolve()}")


if __name__ == "__main__":
    main()