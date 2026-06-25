import sys
import os
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generation import rag_pipeline
from evaluation.metrics import faithfulness, answer_relevance, context_precision, context_recall
from evaluation.test_set import test_set
from evaluation.langsmith_config import get_langsmith_client, log_run

def evaluate_strategy(strategy_name, test_questions, langsmith_client):
    print(f"\n{'='*50}")
    print(f"Evaluating strategy: {strategy_name}")
    print(f"{'='*50}")
    
    results = []
    
    for i, item in enumerate(test_questions):
        print(f"\nQuestion {i+1}/{len(test_questions)}: {item['question']}")
        
        result = rag_pipeline(item["question"], strategy_name)
        
        contexts = result["contexts"]
        response = result["response"]
        
        if not contexts:
            print("No contexts retrieved, skipping...")
            continue
        
        metrics = {
            "faithfulness": faithfulness(response, contexts),
            "answer_relevance": answer_relevance(item["question"], response),
            "context_precision": context_precision(item["question"], contexts),
            "context_recall": context_recall(item["question"], item["ground_truth"], contexts)
        }
        
        print(f"Faithfulness: {metrics['faithfulness']:.2f} | "
              f"Answer Relevance: {metrics['answer_relevance']:.2f} | "
              f"Context Precision: {metrics['context_precision']:.2f} | "
              f"Context Recall: {metrics['context_recall']:.2f}")
        
        log_run(langsmith_client, item["question"], strategy_name, response, contexts, metrics)
        
        results.append({
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "response": response,
            "metrics": metrics
        })
    
    avg_metrics = {
        "faithfulness": sum(r["metrics"]["faithfulness"] for r in results) / len(results),
        "answer_relevance": sum(r["metrics"]["answer_relevance"] for r in results) / len(results),
        "context_precision": sum(r["metrics"]["context_precision"] for r in results) / len(results),
        "context_recall": sum(r["metrics"]["context_recall"] for r in results) / len(results)
    }
    
    avg_metrics["overall"] = sum(avg_metrics.values()) / len(avg_metrics)
    
    print(f"\n--- Average scores for {strategy_name} ---")
    for metric, score in avg_metrics.items():
        print(f"{metric}: {score:.2f}")
    
    return {"strategy": strategy_name, "results": results, "avg_metrics": avg_metrics}

def run_full_evaluation():
    langsmith_client = get_langsmith_client()
    all_results = {}
    
    for strategy in ["fixed_size", "recursive", "semantic", "hierarchical"]:
        result = evaluate_strategy(strategy, test_set, langsmith_client)
        all_results[strategy] = result
        
        os.makedirs("evaluation/results", exist_ok=True)
        with open(f"evaluation/results/{strategy}_results.json", "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved results for {strategy}")
    
    return all_results

if __name__ == "__main__":
    from evaluation.test_set import test_set
    test_set = test_set[:5]
    run_full_evaluation()

#if __name__ == "__main__":
    from evaluation.test_set import test_set
    test_set = test_set[:5]
    
    langsmith_client = get_langsmith_client()
    
    for strategy in ["semantic", "hierarchical"]:
        result = evaluate_strategy(strategy, test_set, langsmith_client)
        os.makedirs("evaluation/results", exist_ok=True)
        with open(f"evaluation/results/{strategy}_results.json", "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved results for {strategy}")