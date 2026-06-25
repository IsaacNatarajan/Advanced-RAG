from openai import OpenAI
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, LLM_MODEL

client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)

def llm_score(prompt):
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "detailed thinking off"},
            {"role": "user", "content": prompt}
        ],
        max_tokens=8192,
        extra_body={"chat_template_kwargs": {"thinking": False}}
    )
    content = response.choices[0].message.content
    if content is None:
        return 0.0
    import re
    numbers = re.findall(r"0\.\d+|1\.0|0\.0|1", content)
    if numbers:
        return min(max(float(numbers[0]), 0.0), 1.0)
    return 0.0

def faithfulness(answer, contexts):
    context = "\n\n".join([c[:300] for c in contexts])
    prompt = f"""Given this context: {context}

And this answer: {answer}

Is the answer fully supported by the context? Reply with just a number: 1.0 for yes, 0.5 for partially, 0.0 for no."""
    return llm_score(prompt)

def answer_relevance(query, answer):
    prompt = f"""Rate how relevant the answer is to the question.
    Score 1.0 if the answer directly and completely addresses the question.
    Score 0.0 if the answer is completely irrelevant.
    
    Question: {query}
    Answer: {answer}
    
    Return only a decimal score between 0.0 and 1.0:"""
    return llm_score(prompt)

def context_precision(query, contexts):
    scores = []
    for ctx in contexts:
        prompt = f"""Rate how relevant this context chunk is to answering the question.
        Score 1.0 if the chunk is highly relevant.
        Score 0.0 if the chunk is completely irrelevant.
        
        Question: {query}
        Context chunk: {ctx[:500]}
        
        Return only a decimal score between 0.0 and 1.0:"""
        scores.append(llm_score(prompt))
    return sum(scores) / len(scores) if scores else 0.0

def context_recall(query, answer, contexts):
    context = "\n\n".join([c[:500] for c in contexts])
    prompt = f"""Rate how well the provided context supports the expected answer.
    Score 1.0 if the context contains all information needed to derive the answer.
    Score 0.0 if the context is missing key information.
    
    Question: {query}
    Expected answer: {answer}
    Context: {context}
    
    Return only a decimal score between 0.0 and 1.0:"""
    return llm_score(prompt)

if __name__ == "__main__":
    query = "What was Apple's total revenue in 2023?"
    answer = "Apple's total revenue in 2023 was $383.3 billion."
    contexts = ["The Company's total net sales were $383.3 billion and net income was $97.0 billion during 2023."]
    
    print(f"Faithfulness: {faithfulness(answer, contexts):.2f}")
    print(f"Answer Relevance: {answer_relevance(query, answer):.2f}")
    print(f"Context Precision: {context_precision(query, contexts):.2f}")
    print(f"Context Recall: {context_recall(query, answer, contexts):.2f}")