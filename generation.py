from openai import OpenAI
import sys
import os
import json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, LLM_MODEL
from retrieval import hybrid_search, search_with_rewriting

def compress_chunks(query, chunks):
    client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)
    
    compressed = []
    for chunk in chunks:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "detailed thinking off"},
                {"role": "user", "content": f"""Extract only the sentences from the following text that are relevant to the query.
If nothing is relevant return 'IRRELEVANT'.
Return only the extracted sentences, no explanation.

Query: {query}
Text: {chunk['text'][:1000]}

Relevant sentences:"""}
            ],
            max_tokens=8192,
            extra_body={"chat_template_kwargs": {"thinking": False}}
        )
        
        content = response.choices[0].message.content
        if content is None:
            continue
        
        compressed_text = content.strip()
        
        if compressed_text != "IRRELEVANT" and compressed_text:
            compressed.append({
                "text": compressed_text,
                "source": chunk["source"],
                "score": chunk["score"],
                "strategy": chunk["strategy"]
            })
    
    print(f"Compressed {len(chunks)} chunks to {len(compressed)} relevant chunks")
    return compressed

def generate_response(query, context_chunks):
    client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)
    
    context = "\n\n".join([f"Source: {c['source']}\n{c['text'][:1000]}" for c in context_chunks])
    
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "detailed thinking off"},
            {"role": "user", "content": f"""You are a financial analyst assistant. Answer the question based only on the provided context.
             If the answer is not in the context, say 'I cannot find this information in the provided documents.'
             
             Context:
             {context}
             
             Question: {query}
             
             Answer:"""}
        ],
        max_tokens=8192,
        extra_body={"chat_template_kwargs": {"thinking": False}}
    )
    
    content = response.choices[0].message.content
    if content is None:
        return "I cannot find this information in the provided documents."
    return content.strip()

def rag_pipeline(query, strategy_name, use_rewriting=True, use_compression=True, top_k=5):
    print(f"\nStrategy: {strategy_name} | Query: {query}")
    
    if use_rewriting:
        chunks = search_with_rewriting(query, strategy_name, top_k=top_k)
    else:
        chunks = hybrid_search(query, strategy_name, top_k=top_k)
    
    if use_compression:
        chunks = compress_chunks(query, chunks)
    
    if not chunks:
        return {
            "query": query,
            "strategy": strategy_name,
            "chunks": [],
            "response": "I cannot find this information in the provided documents.",
            "contexts": []
        }
    
    response = generate_response(query, chunks)
    
    return {
        "query": query,
        "strategy": strategy_name,
        "chunks": chunks,
        "response": response,
        "contexts": [c["text"] for c in chunks]
    }

def run_all_strategies(query):
    results = {}
    for strategy in ["fixed_size", "recursive", "semantic", "hierarchical"]:
        result = rag_pipeline(query, strategy, top_k=7)
        results[strategy] = result
        print(f"Response: {result['response']}\n")
    return results

if __name__ == "__main__":
    query = "What was Apple's total revenue in 2023?"
    results = run_all_strategies(query)
    
    print("\n=== Summary ===")
    for strategy, result in results.items():
        print(f"{strategy}: {result['response'][:100]}")