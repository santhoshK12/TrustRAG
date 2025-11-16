# ingest/chunk_text.py

import os
import json

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
INPUT_PATH = os.path.join(DATA_DIR, "sample.txt")
OUTPUT_PATH = os.path.join(DATA_DIR, "chunks.jsonl")


def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text, max_tokens=400, overlap=80):
    """
    Very simple chunking:
    - Split text into words
    - Make chunks of max_tokens words
    - Overlap between chunks so context is not lost
    """
    words = text.split()
    chunks = []
    step = max_tokens - overlap
    i = 0
    chunk_id = 0

    while i < len(words):
        chunk_words = words[i:i + max_tokens]
        chunk_text = " ".join(chunk_words)
        chunks.append(
            {
                "id": chunk_id,
                "text": chunk_text,
            }
        )
        chunk_id += 1
        i += step

    return chunks


def save_chunks(chunks, path):
    with open(path, "w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Input text not found: {INPUT_PATH}")

    text = load_text(INPUT_PATH)
    chunks = chunk_text(text, max_tokens=400, overlap=80)
    save_chunks(chunks, OUTPUT_PATH)

    print(f"Total chunks created: {len(chunks)}")
    print(f"Saved to: {OUTPUT_PATH}")
