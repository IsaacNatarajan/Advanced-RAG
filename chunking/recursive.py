from langchain_text_splitters import RecursiveCharacterTextSplitter

def recursive_chunking(documents, chunk_size=512, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    all_chunks = []
    for doc in documents:
        chunks = splitter.split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": doc["filename"],
                "chunk_id": f"{doc['filename']}_recursive_{i}",
                "strategy": "recursive"
            })
    
    print(f"Recursive chunking: {len(all_chunks)} chunks created")
    return all_chunks

if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ingest import load_pdfs
    
    documents = load_pdfs()
    chunks = recursive_chunking(documents)
    print(f"Sample chunk:\n{chunks[0]['text'][:300]}")