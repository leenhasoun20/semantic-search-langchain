from pathlib import Path
import re

import pandas as pd
import requests
from bs4 import BeautifulSoup


DATA_PATH = Path("data/human_rights_links.csv")


def clean_text(text: str) -> str:
    """Remove excessive spaces and empty lines from extracted text."""

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fetch_page_text(url: str) -> str:
    """Download a webpage and extract its visible text."""

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/150.0 Safari/537.36"
        )
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=30,
    )

    response.raise_for_status()

    # Helps with older webpages that may not use UTF-8.
    response.encoding = response.apparent_encoding

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove content that is not useful for semantic search.
    for element in soup(
        ["script", "style", "noscript", "nav", "header", "footer"]
    ):
        element.decompose()

    page_text = soup.get_text(separator=" ")

    return clean_text(page_text)


def main() -> None:
    """Read the first dataset URL and display extracted webpage text."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH.resolve()}"
        )

    dataframe = pd.read_csv(DATA_PATH)

    first_row = dataframe.iloc[0]

    title = str(first_row["Title"])
    url = str(first_row["URL"])

    print("=" * 70)
    print("TESTING THE FIRST DOCUMENT")
    print("=" * 70)
    print(f"Title: {title}")
    print(f"URL: {url}")

    try:
        page_text = fetch_page_text(url)
    except requests.RequestException as error:
        print("\nFailed to download the webpage.")
        print(f"Error: {error}")
        return

    print(f"\nExtracted characters: {len(page_text)}")

    print("\nText preview:")
    print("-" * 70)
    print(page_text[:2000])
    print("-" * 70)


if __name__ == "__main__":
    main()