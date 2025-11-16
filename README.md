# TrustRAG: Grounded QA over Long Documents

This project implements a Retrieval-Augmented Generation (RAG) system for long PDF documents.
It supports:

- PDF ingestion and text extraction
- Chunking long documents into overlapping segments
- Dense retrieval over chunks
- Simple question answering demo over the Indian Constitution PDF

To run the demo locally, create a Python virtual environment, install requirements, and run:
  - ingest/read_pdf.py
  - ingest/chunk_text.py
  - retrieval/simple_retrieval.py
