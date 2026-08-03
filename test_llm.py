import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq


MODEL_NAME = "openai/gpt-oss-20b"


def main() -> None:
    """Test the connection between the project and Groq."""

    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY was not found.\n"
            "Make sure the .env file exists in the project root."
        )

    llm = ChatGroq(
        model_name=MODEL_NAME,
        temperature=0,
        max_tokens=200,
    )

    response = llm.invoke(
        "Explain Retrieval-Augmented Generation in one short sentence."
    )

    print("=" * 70)
    print("GROQ LLM TEST")
    print("=" * 70)
    print(f"Model: {MODEL_NAME}")
    print()
    print(response.content)


if __name__ == "__main__":
    main()