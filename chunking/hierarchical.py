from langchain_text_splitters import RecursiveCharacterTextSplitter
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def hierarchical_chunking(documents, parent_chunk_size=2048, child_chunk_size=512, chunk_overlap=50):
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    all_chunks = []
    for doc in documents:
        parent_chunks = parent_splitter.split_text(doc["text"])
        
        for p_i, parent in enumerate(parent_chunks):
            child_chunks = child_splitter.split_text(parent)
            
            for c_i, child in enumerate(child_chunks):
                all_chunks.append({
                    "text": child,
                    "source": doc["filename"],
                    "chunk_id": f"{doc['filename']}_hierarchical_{p_i}_{c_i}",
                    "strategy": "hierarchical",
                    "parent_id": f"{doc['filename']}_parent_{p_i}",
                    "parent_text": parent
                })
    
    print(f"Hierarchical chunking: {len(all_chunks)} chunks created")
    return all_chunks

if __name__ == "__main__":
    from ingest import load_pdfs
    
    documents = load_pdfs()
    chunks = hierarchical_chunking(documents)
    print(f"Sample child chunk:\n{chunks[0]['text'][:300]}")
    print(f"\nSample parent chunk:\n{chunks[0]['parent_text'][:300]}")