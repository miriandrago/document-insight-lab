# Document Insight Lab

**Local document search with traceable evidence and optional RAG-style answer generation.**

An independent educational portfolio project designed to demonstrate practical AI application skills without reusing another team's project, name, datasets, or source code.

## Why this project?

Teams often need to find relevant information across scattered notes. This starter app lets an analyst ask a question about a folder of local text files and inspect exactly which passages were retrieved. An optional locally running LLM can synthesize an answer grounded in those passages.

## What it does

- Reads `.txt` and `.md` documents from a selected local directory.
- Splits text into overlapping passages.
- Ranks passages using TF-IDF and cosine similarity.
- Shows passage identifiers and source filenames for manual verification.
- Optionally sends the retrieved passages to **local Ollama** for a natural-language synthesis with source references.
- Includes synthetic sample documents and automated unit tests.

**No cloud API is required.** When generation is enabled, documents are passed to a local service at `localhost`; the app explicitly blocks non-local Ollama endpoints.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

Open the address printed by Streamlit and try:

> How does the example team review operational risk?

Set the directory to `examples` to use the included **synthetic** demonstration documents.

### Optional local LLM

Install Ollama separately and download a compatible model, for example `ollama pull llama3.2`. Make sure Ollama is running locally. Select **Local Ollama generation** in the app. Without Ollama, use **Evidence only** mode to inspect matching passages.

## Architecture

```text
Local .txt/.md files
        |
 Text extraction and overlapping chunks
        |
 TF-IDF / cosine-similarity retrieval
        |                    \
 Evidence-only response     Optional local Ollama synthesis
        |                    /
        +---- Source-linked evidence ----+
```

## Project scope and honest limitations

- The sample texts are **invented for this demo**; they are not scraped from real organizations.
- Does not directly ingest PDFs, scanned documents, databases, or confidential material.
- Does not use embeddings or a vector database; retrieval is based on TF-IDF.
- Cannot guarantee correctness or complete recall; retrieved passages may miss relevant context.
- This is a small educational prototype, **not** a production document-management system.
- A generated answer can still hallucinate. Always inspect source evidence.
- No claims of measured gains in accuracy or speed are made.

## Future improvements

Evaluate retrieval on a labeled query set; add support for PDFs; compare TF-IDF with embedding-based retrieval; improve document chunking; and add citation verification.

## Provenance and authorship

Created as an **independent portfolio demonstration**. It does not contain the source code, private documents, or institutional data from any other academic project. The design uses common, publicly known information-retrieval concepts.

**Keywords:** Python · Streamlit · TF-IDF · Retrieval · Local LLMs · RAG-style applications · Evaluation · Source attribution
