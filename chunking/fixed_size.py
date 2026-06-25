from langchain_text_splitters import CharacterTextSplitter

def fixed_size_chunking(documents, chunk_size=512, chunk_overlap=50):
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n"
    )
    
    all_chunks = []
    for doc in documents:
        chunks = splitter.split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": doc["filename"],
                "chunk_id": f"{doc['filename']}_fixed_{i}",
                "strategy": "fixed_size"
            })
    
    print(f"Fixed-size chunking: {len(all_chunks)} chunks created")
    return all_chunks

if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ingest import load_pdfs
    
    documents = load_pdfs()
    chunks = fixed_size_chunking(documents)
    print(f"Sample chunk:\n{chunks[0]['text'][:300]}")