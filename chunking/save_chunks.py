import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def save_chunks(chunks, strategy_name):
    os.makedirs("chunking/chunks", exist_ok=True)
    filepath = f"chunking/chunks/{strategy_name}_chunks.json"
    with open(filepath, "w") as f:
        json.dump(chunks, f, indent=2)
    print(f"Saved {len(chunks)} chunks to {filepath}")

def load_chunks(strategy_name):
    filepath = f"chunking/chunks/{strategy_name}_chunks.json"
    with open(filepath, "r") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks from {filepath}")
    return chunks

if __name__ == "__main__":
    from ingest import load_pdfs
    from fixed_size import fixed_size_chunking
    from recursive import recursive_chunking
    from semantic import semantic_chunking
    from hierarchical import hierarchical_chunking

    documents = load_pdfs()

    print("\n--- Fixed Size ---")
    save_chunks(fixed_size_chunking(documents), "fixed_size")

    print("\n--- Recursive ---")
    save_chunks(recursive_chunking(documents), "recursive")

    print("\n--- Semantic ---")
    save_chunks(semantic_chunking(documents), "semantic")

    print("\n--- Hierarchical ---")
    save_chunks(hierarchical_chunking(documents), "hierarchical")

#if __name__ == "__main__":
    from ingest import load_pdfs
    from semantic import semantic_chunking

    documents = load_pdfs()

    print("\n--- Semantic ---")
    save_chunks(semantic_chunking(documents), "semantic")