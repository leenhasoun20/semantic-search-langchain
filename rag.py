import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


INDEX_PATH = Path("data/faiss_index")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"

TOP_K = 4


def create_embedding_model() -> HuggingFaceEmbeddings:
    """Create the same embedding model used when building FAISS."""

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )


def load_vector_store() -> FAISS:
    """Load the saved FAISS vector database."""

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"FAISS index not found at: {INDEX_PATH.resolve()}\n"
            "Run build_index.py first."
        )

    embeddings = create_embedding_model()

    return FAISS.load_local(
        folder_path=str(INDEX_PATH),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )


def create_llm() -> ChatGroq:
    """Create the Groq language model."""

    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
            "GROQ_API_KEY was not found.\n"
            "Make sure the .env file exists in the project root."
        )

    return ChatGroq(
        model=LLM_MODEL,
        temperature=0,
        max_tokens=600,
        timeout=60,
        max_retries=2,
    )


def format_context(results: list[tuple]) -> str:
    """Combine retrieved chunks into one context string."""

    context_sections = []

    for index, (document, score) in enumerate(results, start=1):
        title = document.metadata.get(
            "title",
            "Unknown title",
        )

        source = document.metadata.get(
            "source",
            "Unknown source",
        )

        chunk_index = document.metadata.get(
            "chunk_index",
            "Unknown",
        )

        section = (
            f"[Document {index}]\n"
            f"Title: {title}\n"
            f"Source: {source}\n"
            f"Chunk index: {chunk_index}\n"
            f"Retrieved text:\n{document.page_content}"
        )

        context_sections.append(section)

    return "\n\n".join(context_sections)


def generate_answer(
    question: str,
    context: str,
    llm: ChatGroq,
) -> str:
    """Generate an answer grounded only in retrieved context."""

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a human-rights research assistant.

Answer the user's question using only the retrieved context.

Rules:
1. Do not invent information.
2. If the context does not contain enough information, say:
   "I could not find enough information in the retrieved documents."
3. Give a clear and concise answer.
4. Do not claim that information comes from a document unless it
   appears in the provided context.
5. Mention the relevant document titles when appropriate.
""",
            ),
            (
                "human",
                """
Retrieved context:

{context}

User question:

{question}

Provide the final grounded answer:
""",
            ),
        ]
    )

    chain = prompt | llm | StrOutputParser()

    return chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )


def display_sources(results: list[tuple]) -> None:
    """Display the sources used to generate the final answer."""

    print()
    print("SOURCES")
    print("-" * 80)

    displayed_sources = set()

    for document, score in results:
        title = document.metadata.get(
            "title",
            "Unknown title",
        )

        source = document.metadata.get(
            "source",
            "Unknown source",
        )

        source_key = (title, source)

        if source_key in displayed_sources:
            continue

        displayed_sources.add(source_key)

        print(f"- {title}")
        print(f"  {source}")
        print(f"  Distance score: {score:.4f}")
        print()


def main() -> None:
    """Run the complete RAG pipeline in the terminal."""

    print("=" * 80)
    print("HUMAN RIGHTS RAG APPLICATION")
    print("=" * 80)
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"LLM model: {LLM_MODEL}")
    print(f"Retrieved chunks: {TOP_K}")
    print()
    print("Loading FAISS and the language model...")

    vector_store = load_vector_store()
    llm = create_llm()

    print("RAG application is ready.")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        print()

        question = input("Enter your question: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("RAG application stopped.")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        print("\nRetrieving relevant document chunks...")

        results = vector_store.similarity_search_with_score(
            query=question,
            k=TOP_K,
        )

        context = format_context(results)

        print("Generating a grounded answer...")

        try:
            answer = generate_answer(
                question=question,
                context=context,
                llm=llm,
            )

        except Exception as error:
            print("\nThe LLM request failed.")
            print(f"Error: {error}")
            continue

        print()
        print("=" * 80)
        print("FINAL ANSWER")
        print("=" * 80)
        print(answer)

        display_sources(results)


if __name__ == "__main__":
    main()