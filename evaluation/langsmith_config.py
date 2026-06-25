import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LANGSMITH_API_KEY, LANGSMITH_PROJECT
from langsmith import Client

def get_langsmith_client():
    return Client(api_key=LANGSMITH_API_KEY)

def log_run(client, query, strategy, response, contexts, metrics):
    client.create_run(
        name=f"rag_{strategy}",
        run_type="chain",
        project_name=LANGSMITH_PROJECT,
        inputs={
            "query": query,
            "strategy": strategy
        },
        outputs={
            "response": response,
            "contexts": contexts,
            "faithfulness": metrics["faithfulness"],
            "answer_relevance": metrics["answer_relevance"],
            "context_precision": metrics["context_precision"],
            "context_recall": metrics["context_recall"]
        }
    )

if __name__ == "__main__":
    client = get_langsmith_client()
    projects = client.list_projects()
    print("LangSmith connected successfully")
    print(f"Project: {LANGSMITH_PROJECT}")