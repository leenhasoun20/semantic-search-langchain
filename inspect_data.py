from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/human_rights_links.csv")


def main() -> None:
    """Read the CSV dataset and display basic information."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH.resolve()}\n"
            "Make sure the CSV file is inside the data folder."
        )

    dataframe = pd.read_csv(DATA_PATH)

    print("=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)

    print(f"Number of rows: {len(dataframe)}")
    print(f"Columns: {list(dataframe.columns)}")

    print("\nMissing values:")
    print(dataframe.isnull().sum())

    print("\nDuplicate rows:")
    print(dataframe.duplicated().sum())

    print("\nFirst 5 rows:")
    print(dataframe.head().to_string(index=False))


if __name__ == "__main__":
    main()