import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_results(strategy_name):
    filepath = f"evaluation/results/{strategy_name}_results.json"
    with open(filepath, "r") as f:
        return json.load(f)

def compare_results():
    strategies = ["fixed_size", "recursive", "semantic", "hierarchical"]
    all_results = {}
    
    for strategy in strategies:
        try:
            results = load_results(strategy)
            all_results[strategy] = results["avg_metrics"]
        except FileNotFoundError:
            print(f"No results found for {strategy}")
    
    print("\n" + "="*70)
    print("FINAL COMPARISON ACROSS ALL CHUNKING STRATEGIES")
    print("="*70)
    
    metrics = ["faithfulness", "answer_relevance", "context_precision", "context_recall", "overall"]
    
    # Print header
    print(f"\n{'Strategy':<20} {'Faith':>8} {'Ans.Rel':>8} {'Ctx.Pre':>8} {'Ctx.Rec':>8} {'Overall':>8}")
    print("-"*70)
    
    # Print scores
    for strategy, metrics_scores in all_results.items():
        print(f"{strategy:<20} "
              f"{metrics_scores['faithfulness']:>8.2f} "
              f"{metrics_scores['answer_relevance']:>8.2f} "
              f"{metrics_scores['context_precision']:>8.2f} "
              f"{metrics_scores['context_recall']:>8.2f} "
              f"{metrics_scores['overall']:>8.2f}")
    
    print("-"*70)
    
    # Best strategy per metric
    print("\nBest strategy per metric:")
    for metric in metrics:
        best = max(all_results.items(), key=lambda x: x[1][metric])
        print(f"  {metric:<20}: {best[0]} ({best[1][metric]:.2f})")
    
    # Overall winner
    best_overall = max(all_results.items(), key=lambda x: x[1]["overall"])
    print(f"\n🏆 Best overall strategy: {best_overall[0]} ({best_overall[1]['overall']:.2f})")

if __name__ == "__main__":
    compare_results()