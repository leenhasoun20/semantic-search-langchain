from pathlib import Path
import json
import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


DATA_PATH = Path("data/human_rights_links.csv")
OUTPUT_PATH = Path("data/processed_documents.jsonl")

MAX_DOCUMENTS = None

REQUEST_DELAY_SECONDS = 0.5


def create_session() -> requests.Session:
    """Create a requests session with automatic retries."""

    retry_strategy = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
    )

    adapter = HTTPAdapter(max_retries=retry_strategy)

    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/150.0 Safari/537.36"
            )
        }
    )

    return session


def clean_text(text: str) -> str:
    """Clean extracted webpage text."""

    archive_message = (
        "This site was archived on 2023-02-01 and is no longer "
        "receiving updates. Links, accessibility, and other "
        "functionality may be limited."
    )

    text = text.replace(archive_message, " ")

    # تحويل المسافات والأسطر الكثيرة إلى مسافة واحدة.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def fetch_page_text(
    session: requests.Session,
    url: str,
) -> str:
    """Download one webpage and extract its visible text."""

    response = session.get(
        url,
        timeout=30,
    )

    response.raise_for_status()

    # بعض صفحات الموقع قديمة، لذلك نكتشف الترميز المناسب.
    response.encoding = response.apparent_encoding

    soup = BeautifulSoup(response.text, "html.parser")

    # حذف العناصر غير المفيدة لمحرك البحث.
    for element in soup(
        [
            "script",
            "style",
            "noscript",
            "nav",
            "header",
            "footer",
            "form",
        ]
    ):
        element.decompose()

    page_text = soup.get_text(
        separator=" ",
        strip=True,
    )

    return clean_text(page_text)


def main() -> None:
    """Download dataset webpages and save their cleaned content."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH.resolve()}"
        )

    dataframe = pd.read_csv(DATA_PATH)

    required_columns = {"URL", "Title"}

    if not required_columns.issubset(dataframe.columns):
        raise ValueError(
            "The CSV file must contain URL and Title columns."
        )

    if MAX_DOCUMENTS is not None:
        selected_rows = dataframe.head(MAX_DOCUMENTS)
    else:
        selected_rows = dataframe

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    session = create_session()

    successful_documents = 0
    failed_documents = []

    total_documents = len(selected_rows)

    print("=" * 70)
    print("PREPARING DOCUMENTS")
    print("=" * 70)
    print(f"Documents to process: {total_documents}")
    print(f"Output file: {OUTPUT_PATH}")
    print()

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as output_file:

        for position, (_, row) in enumerate(
            selected_rows.iterrows(),
            start=1,
        ):
            title = str(row["Title"]).strip()
            url = str(row["URL"]).strip()

            print(
                f"[{position}/{total_documents}] "
                f"Downloading: {title}"
            )

            try:
                page_text = fetch_page_text(
                    session=session,
                    url=url,
                )

                if len(page_text) < 200:
                    raise ValueError(
                        "The extracted text is too short."
                    )

                document_record = {
                    "title": title,
                    "url": url,
                    "text": page_text,
                }

                output_file.write(
                    json.dumps(
                        document_record,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                successful_documents += 1

                print(
                    f"    Success: "
                    f"{len(page_text):,} characters"
                )

            except (
                requests.RequestException,
                ValueError,
            ) as error:
                failed_documents.append(
                    {
                        "title": title,
                        "url": url,
                        "error": str(error),
                    }
                )

                print(f"    Failed: {error}")

            time.sleep(REQUEST_DELAY_SECONDS)

    print()
    print("=" * 70)
    print("PREPARATION SUMMARY")
    print("=" * 70)
    print(
        f"Successful documents: "
        f"{successful_documents}"
    )
    print(
        f"Failed documents: "
        f"{len(failed_documents)}"
    )
    print(
        f"Saved to: "
        f"{OUTPUT_PATH.resolve()}"
    )

    if failed_documents:
        print("\nFailed URLs:")

        for failure in failed_documents:
            print(
                f"- {failure['title']}: "
                f"{failure['error']}"
            )


if __name__ == "__main__":
    main()