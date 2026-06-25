# Advanced RAG System with Multiple Chunking Strategies

A practical, side-by-side evaluation framework comparing four distinct document chunking strategies on complex financial data (Apple's 2022 & 2023 10-K filings). Built using NVIDIA NIM optimization models, Qdrant vector storage, LangChain orchestration, custom LLM-as-a-Judge evaluations, and a Streamlit chatbot UI.

---

## 🚀 Overview & Key Findings

Most RAG systems fail in production because of poor document chunking. This repository contains an evaluation pipeline designed to test how document segmentation impacts retrieval precision and generation quality. 

After benchmarking across identical multi-document financial queries, **Semantic Chunking** achieved the highest overall score, while **Hierarchical Chunking** yielded zero hallucinations.

### Evaluation Benchmarks

| Strategy | Faithfulness | Answer Relevance | Context Precision | Context Recall | Overall Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Semantic** | 0.90 | 1.00 | 0.76 | 0.80 | **0.86 🏆** |
| **Hierarchical** | 1.00 | 1.00 | 0.69 | 0.54 | **0.81** |
| **Recursive** | 0.70 | 1.00 | 0.89 | 0.60 | **0.80** |
| **Fixed-size** | 0.70 | 1.00 | 0.62 | 0.60 | **0.73** |

---

## 🛠️ Tech Stack

* **Embedding Model:** `nvidia/llama-nemotron-embed-1b-v2` (via NVIDIA NIM)
* **Large Language Model (LLM):** `nvidia/llama-3.3-nemotron-super-49b-v1.5`
* **Vector Database:** Qdrant (Deployed locally via Docker)
* **Orchestration & Tracing:** LangChain & LangSmith
* **User Interface:** Streamlit

---

## 🧠 Core Advanced Features

1. **Four Chunking Strategies:**
   * **Fixed-size:** Simple N-character splits with token overlap.
   * **Recursive Character:** Smart paragraph/sentence boundary splits.
   * **Semantic:** Text splits driven by embedding cosine similarity drops between sentences (tuned to a 0.6 threshold).
   * **Hierarchical (Parent-Child):** Small child chunks (512 tokens) track specific targets, returning full parent blocks (2048 tokens) to preserve deep context.
2. **Query Rewriting:** Generates 3 multi-aspect variations of user input to maximize semantic coverage.
3. **Hybrid Search:** Fuses dense vector embeddings (0.7 weight) with BM25 keyword matching (0.3 weight) to pin down exact financial metrics.
4. **Contextual Compression:** Filters noise by extracting only the specific sentences relevant to the query before LLM inference.
5. **Custom LLM-as-a-Judge Evaluation:** Robust custom-built metrics tracing Faithfulness, Answer Relevance, Context Precision, and Context Recall directly integrated with LangSmith.

---

## 📦 Installation & Setup

### Prerequisites
* Docker installed and running
* NVIDIA NIM API Key
* Python 3.10+

### Step-by-Step Setup

1. Clone the Repository:
    git clone [https://github.com/IsaacNatarajan/Advanced-RAG.git](https://github.com/IsaacNatarajan/Advanced-RAG.git)
    cd Advanced-RAG

2. Configure Environment Variables (.env):
    NVIDIA_API_KEY=your_nvidia_nim_api_key_here
    LANGSMITH_API_KEY=your_langsmith_api_key_here
    LANGCHAIN_TRACING_V2=true
   *(Note: The .env file is explicitly included in the .gitignore to protect sensitive credential leakages.)*

3. Install Dependencies:
    pip install -r requirements.txt

4. Start Qdrant Vector Database:
    docker run -d -p 6333:6333 qdrant/qdrant

---

## 💻 Running the Application

### Ingestion & Vectorization
To process the Apple 10-K PDFs and populate the individual Qdrant strategy collections:
    python ingest.py
*(Ingestion automatically splits payloads into safe batches of 100 to eliminate timeout constraints).*

### Launch the UI Chatbot
Run the interactive Streamlit application to query the data and compare strategies in real time:
    streamlit run app.py

---

## 💡 Key Development Lessons

* **NVIDIA Nemotron Quirks:** Ensure `max_tokens` is set to `8192+` and explicitly pass `extra_body={"chat_template_kwargs": {"thinking": False}}` to suppress the internal thinking loop from consuming the token budget.
* **Asymmetric Embeddings:** Always declare explicit input types during vector interactions: `input_type="passage"` for document ingestion and `input_type="query"` for active searches.
* **Semantic Tuning Guardrails:** High threshold bounds (e.g., 0.8) lead to hyper-fragmented text fragments. Setting a 0.6 threshold paired with a minimum chunk character limit optimizes context retention.
