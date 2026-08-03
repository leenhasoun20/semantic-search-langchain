from pathlib import Path
import json

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


INPUT_PATH = Path("data/processed_documents.jsonl")
OUTPUT_PATH = Path("data/processed_chunks.jsonl")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_documents() -> list[Document]:
    """Load processed records as LangChain Documents."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Processed documents file not found at: "
            f"{INPUT_PATH.resolve()}"
        )

    documents: list[Document] = []

    with INPUT_PATH.open("r", encoding="utf-8") as input_file:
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

            title = str(record.get("title", "")).strip()
            url = str(record.get("url", "")).strip()
            text = str(record.get("text", "")).strip()

            if not text:
                print(f"Skipping line {line_number}: empty text")
                continue

            document = Document(
                page_content=text,
                metadata={
                    "title": title,
                    "source": url,
                    "document_index": len(documents),
                },
            )

            documents.append(document)

    return documents


def split_documents(
    documents: list[Document],
) -> list[Document]:
    """Split documents into overlapping text chunks."""

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []

    for document in documents:
        document_chunks = text_splitter.split_documents([document])

        for chunk_index, chunk in enumerate(document_chunks):
            chunk.metadata["chunk_index"] = chunk_index
            all_chunks.append(chunk)

    return all_chunks


def save_chunks(chunks: list[Document]) -> None:
    """Save text chunks into a JSONL file."""

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            record = {
                "text": chunk.page_content,
                "metadata": chunk.metadata,
            }

            output_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def main() -> None:
    print("=" * 70)
    print("CREATING TEXT CHUNKS")
    print("=" * 70)

    documents = load_documents()

    print(f"Loaded documents: {len(documents)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")

    chunks = split_documents(documents)
    save_chunks(chunks)

    print(f"Created chunks: {len(chunks)}")
    print(f"Saved to: {OUTPUT_PATH.resolve()}")

    if chunks:
        first_chunk = chunks[0]

        print("\nFIRST CHUNK SAMPLE")
        print("-" * 70)
        print(f"Title: {first_chunk.metadata.get('title')}")
        print(f"Chunk index: {first_chunk.metadata.get('chunk_index')}")
        print(f"Characters: {len(first_chunk.page_content)}")
        print()
        print(first_chunk.page_content[:500])
        print("-" * 70)


if __name__ == "__main__":
    main()