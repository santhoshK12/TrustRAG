import os
import json
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# === Paths ===
CHUNK_FILE = "data/chunks.jsonl"      # <-- we now use the REAL file
INDEX_FILE = "data/chunk_index.pkl"   # where we save embeddings
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks():
    """Load chunks from chunks.jsonl and return a list of dicts."""
    if not os.path.exists(CHUNK_FILE):
        raise FileNotFoundError(f"Chunk file not found: {CHUNK_FILE}")

    chunks = []
    with open(CHUNK_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            # try to find the text field
            text = (
                obj.get("text")
                or obj.get("chunk_text")
                or obj.get("content")
                or ""
            )

            if not text.strip():
                continue

            chunks.append(
                {
                    "id": obj.get("id", len(chunks)),
                    "text": text,
                    "meta": {k: v for k, v in obj.items() if k not in ["text", "chunk_text", "content"]},
                }
            )

    if not chunks:
        raise ValueError("No chunks loaded. Check your chunks.jsonl content.")

    print(f"Loaded {len(chunks)} chunks from {CHUNK_FILE}")
    return chunks


def get_model():
    """Load sentence-transformer model."""
    print("Loading model...")
    model = SentenceTransformer(MODEL_NAME)
    return model


def build_index():
    """Encode all chunks and save the index to disk."""
    chunks = load_chunks()
    model = get_model()

    texts = [c["text"] for c in chunks]
    print(f"Encoding {len(texts)} chunks...")

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    index_data = {
        "chunks": chunks,
        "embeddings": embeddings,
        "model_name": MODEL_NAME,
    }

    with open(INDEX_FILE, "wb") as f:
        pickle.dump(index_data, f)

    print(f"Index saved to {INDEX_FILE}")


def load_index():
    """Load the index (chunks + embeddings) from disk."""
    if not os.path.exists(INDEX_FILE):
        raise FileNotFoundError(
            f"Index file not found: {INDEX_FILE}. Run option 1 (Build index) first."
        )

    with open(INDEX_FILE, "rb") as f:
        index_data = pickle.load(f)

    return index_data


def ask_question():
    """Interactive QA over the chunk index."""
    index_data = load_index()
    chunks = index_data["chunks"]
    embeddings = index_data["embeddings"]

    model = get_model()

    print("\nYou can now ask questions about the PDF.")
    print("Type 'q' to quit.\n")

    while True:
        query = input("Question: ").strip()
        if query.lower() in ("q", "quit", "exit"):
            print("Bye.")
            break

        if not query:
            continue

        # Encode query
        query_emb = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        # Compute cosine similarity
        sims = cosine_similarity(query_emb, embeddings)[0]

        top_k = 5
        top_indices = np.argsort(-sims)[:top_k]

        print("\nTop matches:\n")
        for rank, idx in enumerate(top_indices, start=1):
            score = float(sims[idx])
            text = chunks[idx]["text"]
            print(f"--- Rank {rank} | score={score:.3f} ---")
            # print only first 400 chars to keep it readable
            print(text[:400].replace("\n", " "))
            print()

        print("-" * 60)


if __name__ == "__main__":
    print("1) Build index")
    print("2) Ask question")
    choice = input("Choose option (1/2): ").strip()

    if choice == "1":
        build_index()
    elif choice == "2":
        ask_question()
    else:
        print("Invalid choice.")
