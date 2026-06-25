import numpy as np
from openai import OpenAI
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, EMBED_MODEL

def get_embedding(text, client):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
        extra_body={"input_type": "passage"}
    )
    return response.data[0].embedding

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def semantic_chunking(documents, threshold=0.6, min_chunk_size=200):
    client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)
    
    all_chunks = []
    for doc in documents:
        print(f"Semantic chunking {doc['filename']}...")
        sentences = [s.strip() for s in doc["text"].split(".") if s.strip()]
        
        print(f"Embedding {len(sentences)} sentences...")
        embeddings = []
        for i, sentence in enumerate(sentences):
            emb = get_embedding(sentence, client)
            embeddings.append(emb)
            if i % 100 == 0:
                print(f"  {i}/{len(sentences)} embedded")
        
        chunks = []
        current_chunk = sentences[0]
        
        for i in range(1, len(sentences)):
            sim = cosine_similarity(embeddings[i-1], embeddings[i])
            if sim < threshold and len(current_chunk) >= min_chunk_size:
                chunks.append(current_chunk)
                current_chunk = sentences[i]
            else:
                current_chunk += ". " + sentences[i]
        chunks.append(current_chunk)
        
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": doc["filename"],
                "chunk_id": f"{doc['filename']}_semantic_{i}",
                "strategy": "semantic"
            })
        
        print(f"Created {len(chunks)} chunks from {doc['filename']}")
    
    print(f"Semantic chunking total: {len(all_chunks)} chunks")
    return all_chunks

if __name__ == "__main__":
    from ingest import load_pdfs
    documents = load_pdfs()
    chunks = semantic_chunking(documents)
    print(f"Sample chunk:\n{chunks[0]['text'][:300]}")