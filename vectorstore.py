from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from openai import OpenAI
import json
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, EMBED_MODEL

COLLECTION_NAMES = {
    "fixed_size": "fixed_size_collection",
    "recursive": "recursive_collection",
    "semantic": "semantic_collection",
    "hierarchical": "hierarchical_collection"
}

VECTOR_SIZE = 2048

def get_client():
    return QdrantClient(host="localhost", port=6333)

def create_collections():
    client = get_client()
    
    for strategy, collection_name in COLLECTION_NAMES.items():
        existing = [c.name for c in client.get_collections().collections]
        if collection_name in existing:
            client.delete_collection(collection_name)
            print(f"Deleted existing collection: {collection_name}")
        
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE
            )
        )
        print(f"Created collection: {collection_name}")

def get_embedding(text, client):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
        extra_body={"input_type": "passage"}
    )
    return response.data[0].embedding


def store_chunks(chunks, strategy_name):
    qdrant = get_client()
    openai_client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)
    collection_name = COLLECTION_NAMES[strategy_name]
    
    print(f"Embedding and storing {len(chunks)} chunks for {strategy_name}...")
    
    batch_size = 100
    points_batch = []
    
    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk["text"], openai_client)
        
        payload = {
            "text": chunk["text"],
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "strategy": chunk["strategy"]
        }
        
        if "parent_text" in chunk:
            payload["parent_text"] = chunk["parent_text"]
            payload["parent_id"] = chunk["parent_id"]
        
        points_batch.append(PointStruct(
            id=i,
            vector=embedding,
            payload=payload
        ))
        
        if len(points_batch) == batch_size:
            qdrant.upsert(collection_name=collection_name, points=points_batch)
            print(f"  Upserted {i+1}/{len(chunks)}")
            points_batch = []
    
    if points_batch:
        qdrant.upsert(collection_name=collection_name, points=points_batch)
        print(f"  Upserted {len(chunks)}/{len(chunks)}")
    
    print(f"Stored {len(chunks)} points in {collection_name}")

def load_chunks(strategy_name):
    filepath = f"chunking/chunks/{strategy_name}_chunks.json"
    with open(filepath, "r") as f:
        return json.load(f)

if __name__ == "__main__":
    create_collections()
    
    for strategy in ["fixed_size", "recursive", "semantic", "hierarchical"]:
        chunks = load_chunks(strategy)
        store_chunks(chunks, strategy)


#if __name__ == "__main__":
    import json
    
    def load_chunks(strategy_name):
        filepath = f"chunking/chunks/{strategy_name}_chunks.json"
        with open(filepath, "r") as f:
            return json.load(f)
    
    client = get_client()
    client.delete_collection("semantic_collection")
    client.create_collection(
        collection_name="semantic_collection",
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
    )
    print("Recreated semantic collection")
    
    chunks = load_chunks("semantic")
    store_chunks(chunks, "semantic")