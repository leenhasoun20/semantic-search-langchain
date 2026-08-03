from pathlib import Path

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


INDEX_PATH = Path("data/faiss_index")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


st.set_page_config(
    page_title="Human Rights Semantic Search",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading the semantic search engine...")
def load_search_engine() -> FAISS:
    """
    Load the embedding model and the saved FAISS index.

    Streamlit caches this resource so it is not loaded again
    every time the page reruns.
    """

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"FAISS index not found at: {INDEX_PATH.resolve()}"
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )

    vector_store = FAISS.load_local(
        folder_path=str(INDEX_PATH),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )

    return vector_store


def display_result(
    rank: int,
    document,
    score: float,
) -> None:
    """Display one semantic-search result."""

    title = document.metadata.get(
        "title",
        "Unknown title",
    )

    source = document.metadata.get(
        "source",
        "",
    )

    chunk_index = document.metadata.get(
        "chunk_index",
        "Unknown",
    )

    with st.expander(
        f"Result {rank}: {title}",
        expanded=(rank == 1),
    ):
        score_column, chunk_column = st.columns(2)

        with score_column:
            st.metric(
                label="Distance score",
                value=f"{score:.4f}",
            )

        with chunk_column:
            st.metric(
                label="Chunk index",
                value=str(chunk_index),
            )

        st.caption(
            "A lower distance score means greater semantic similarity."
        )

        st.markdown("#### Retrieved text")

        st.write(document.page_content)

        if source:
            st.markdown(
                f"**Source:** [{source}]({source})"
            )


def main() -> None:
    """Run the Streamlit semantic-search interface."""

    st.title("🔎 Human Rights Semantic Search Engine")

    st.write(
        "Search across international human-rights documents "
        "using semantic similarity rather than exact keyword matching."
    )

    st.info(
        "The system contains 164 documents divided into "
        "5,325 searchable text chunks."
    )

    with st.sidebar:
        st.header("Search settings")

        top_k = st.slider(
            label="Number of results",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
        )

        st.markdown("---")

        st.markdown("### Implementation")

        st.write(
            "- LangChain\n"
            "- Hugging Face Embeddings\n"
            "- all-MiniLM-L6-v2\n"
            "- FAISS Vector Store\n"
            "- Streamlit"
        )

    try:
        vector_store = load_search_engine()

    except Exception as error:
        st.error(
            "The search engine could not be loaded."
        )

        st.exception(error)
        st.stop()

    query = st.text_input(
        label="Enter your search query",
        placeholder=(
            "Example: How are children protected "
            "during armed conflict?"
        ),
    )

    search_button = st.button(
        "Search",
        type="primary",
        use_container_width=True,
    )

    if search_button:
        cleaned_query = query.strip()

        if not cleaned_query:
            st.warning(
                "Please enter a search query."
            )

        else:
            with st.spinner(
                "Searching for the most relevant text chunks..."
            ):
                results = (
                    vector_store.similarity_search_with_score(
                        query=cleaned_query,
                        k=top_k,
                    )
                )

            st.success(
                f"Found {len(results)} relevant results."
            )

            st.markdown(
                f"### Results for: “{cleaned_query}”"
            )

            for rank, (document, score) in enumerate(
                results,
                start=1,
            ):
                display_result(
                    rank=rank,
                    document=document,
                    score=score,
                )

    else:
        st.markdown("### Example queries")

        st.code(
            "What rights do women have against discrimination?\n"
            "How are children protected during armed conflict?\n"
            "What are the purposes of the United Nations?"
        )


if __name__ == "__main__":
    main()