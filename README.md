# Human Rights Semantic Search Engine

A semantic search engine built with LangChain that retrieves the most relevant text chunks from a collection of international human-rights documents.

Unlike traditional keyword search, this project uses text embeddings and vector similarity to retrieve documents based on meaning.

## Project Overview

The provided dataset contains 164 human-rights document titles and webpage URLs.

The project performs the following pipeline:

```text
CSV Dataset
    ↓
Download webpage content
    ↓
Clean extracted text
    ↓
Split documents into overlapping chunks
    ↓
Generate text embeddings
    ↓
Store vectors in FAISS
    ↓
Retrieve the most relevant chunks for a user query
```

The final system contains:

- 164 human-rights documents
- 5,325 searchable text chunks
- A command-line search interface
- A Streamlit web interface

## Technologies

- Python
- LangChain
- Hugging Face Sentence Transformers
- `sentence-transformers/all-MiniLM-L6-v2`
- FAISS
- Beautiful Soup
- Pandas
- Streamlit

## Implementation Choices

### Document Extraction

The original CSV file contains document titles and URLs rather than the complete document text.

The application downloads each webpage using `requests` and extracts its visible content using Beautiful Soup.

### Text Chunking

Documents are divided using LangChain's `RecursiveCharacterTextSplitter`.

```text
Chunk size: 1000 characters
Chunk overlap: 200 characters
```

The overlap helps preserve context when information appears near the boundary between two chunks.

### Embedding Model

The project uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

This model is lightweight, free, and suitable for English semantic-search applications running locally on a CPU.

### Vector Store

FAISS stores the chunk embeddings and performs fast vector-similarity searches.

The application returns the chunks whose embeddings are closest to the embedding of the user's query.

## Project Structure

```text
semantic-search-langchain/
├── data/
│   └── human_rights_links.csv
├── app.py
├── build_index.py
├── create_chunks.py
├── fetch_sample.py
├── inspect_data.py
├── prepare_documents.py
├── search.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd semantic-search-langchain
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Prepare the Data

Download and clean the webpages:

```bash
python prepare_documents.py
```

Split the documents into text chunks:

```bash
python create_chunks.py
```

Generate embeddings and build the FAISS index:

```bash
python build_index.py
```

## Run the Terminal Search Engine

```bash
python search.py
```

Type a query and the system will return the three most relevant text chunks.

Type `exit` or `quit` to stop the program.

## Run the Streamlit Interface

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Example Queries

```text
What are the purposes of the United Nations?

What rights do women have against discrimination?

How are children protected during armed conflict?
```

## Example Retrieval

For the query:

```text
How are children protected during armed conflict?
```

The system retrieves relevant chunks from documents such as:

- Optional Protocol to the Convention on the Rights of the Child on the involvement of children in armed conflicts
- Protocol Additional to the Geneva Conventions of 12 August 1949

## Semantic Search vs. Full RAG

This project implements the retrieval component of a RAG system.

```text
Current project:
Query → Embedding → Similarity Search → Relevant Chunks

Full RAG system:
Query → Retrieval → Relevant Chunks → LLM → Generated Answer
```

An LLM can later be added to generate a final answer using the retrieved chunks as context.