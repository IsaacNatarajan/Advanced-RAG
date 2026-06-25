from rank_bm25 import BM25Okapi
import json
from qdrant_client import QdrantClient
from openai import OpenAI
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, EMBED_MODEL
from vectorstore import COLLECTION_NAMES, get_client

def get_query_embedding(query):
    client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=query,
        extra_body={"input_type": "query"}
    )
    return response.data[0].embedding

def vector_search(query, strategy_name, top_k=5):
    qdrant = get_client()
    collection_name = COLLECTION_NAMES[strategy_name]
    
    query_embedding = get_query_embedding(query)
    
    results = qdrant.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=top_k
    ).points
    
    chunks = []
    for result in results:
        # For hierarchical, return parent text for richer context
        if strategy_name == "hierarchical" and "parent_text" in result.payload:
            text = result.payload["parent_text"]
        else:
            text = result.payload["text"]
        
        chunks.append({
            "text": text,
            "source": result.payload["source"],
            "score": result.score,
            "strategy": strategy_name
        })
    
    return chunks

def rewrite_query(query):
    client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)
    
    response = client.chat.completions.create(
        model="nvidia/llama-3.3-nemotron-super-49b-v1.5",
        messages=[
            {"role": "system", "content": "detailed thinking off"},
            {"role": "user", "content": f"""Rewrite the following query to improve retrieval from financial documents.
             Generate 3 different versions of the query that capture different aspects.
             Return only the 3 queries, one per line, no numbering or explanation.
             
             Original query: {query}"""}
        ],
        max_tokens=8192,
        extra_body={"chat_template_kwargs": {"thinking": False}}
    )
    
    content = response.choices[0].message.content
    if content is None:
        print("Query rewriting returned None, using original query")
        return [query]
    
    rewritten = content.strip().split("\n")
    rewritten = [q.strip() for q in rewritten if q.strip()]
    print(f"Original: {query}")
    print(f"Rewritten queries: {rewritten}")
    return rewritten

def search_with_rewriting(query, strategy_name, top_k=5):
    rewritten_queries = rewrite_query(query)
    
    all_results = []
    seen_texts = set()
    
    for q in rewritten_queries:
        results = vector_search(q, strategy_name, top_k=3)
        for r in results:
            if r["text"] not in seen_texts:
                all_results.append(r)
                seen_texts.add(r["text"])
    
    all_results = sorted(all_results, key=lambda x: x["score"], reverse=True)[:top_k]
    return all_results

def load_chunks_for_bm25(strategy_name):
    filepath = f"chunking/chunks/{strategy_name}_chunks.json"
    with open(filepath, "r") as f:
        return json.load(f)

def bm25_search(query, chunks, top_k=5):
    tokenized_corpus = [chunk["text"].lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            "text": chunks[idx]["text"],
            "source": chunks[idx]["source"],
            "score": scores[idx],
            "strategy": chunks[idx]["strategy"]
        })
    return results

def hybrid_search(query, strategy_name, top_k=5, dense_weight=0.7, bm25_weight=0.3):
    dense_results = vector_search(query, strategy_name, top_k=top_k*2)
    
    chunks = load_chunks_for_bm25(strategy_name)
    bm25_results = bm25_search(query, chunks, top_k=top_k*2)
    
    def normalize(results):
        if not results:
            return results
        max_score = max(r["score"] for r in results)
        min_score = min(r["score"] for r in results)
        for r in results:
            if max_score != min_score:
                r["score"] = (r["score"] - min_score) / (max_score - min_score)
            else:
                r["score"] = 1.0
        return results
    
    dense_results = normalize(dense_results)
    bm25_results = normalize(bm25_results)
    
    combined = {}
    for r in dense_results:
        combined[r["text"]] = {"data": r, "score": r["score"] * dense_weight}
    
    for r in bm25_results:
        if r["text"] in combined:
            combined[r["text"]]["score"] += r["score"] * bm25_weight
        else:
            combined[r["text"]] = {"data": r, "score": r["score"] * bm25_weight}
    
    final_results = sorted(combined.values(), key=lambda x: x["score"], reverse=True)[:top_k]
    return [{"text": r["data"]["text"], "source": r["data"]["source"], "score": r["score"], "strategy": strategy_name} for r in final_results]

if __name__ == "__main__":
    query = "What was Apple's total revenue in 2023?"
    
    print("\n=== Testing Hybrid Search ===")
    results = hybrid_search(query, "fixed_size")
    for r in results:
        print(f"Score: {r['score']:.4f} | {r['text'][:150]}")