import streamlit as st
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from generation import rag_pipeline

st.set_page_config(page_title="Financial RAG Chatbot", page_icon="💹", layout="wide")

st.title("💹 Financial RAG Chatbot")
st.caption("Ask questions about Apple's 2022 and 2023 annual reports")

# Sidebar
with st.sidebar:
    st.header("Settings")
    strategy = st.selectbox(
        "Chunking Strategy",
        ["fixed_size", "recursive", "semantic", "hierarchical"],
        index=1
    )
    use_rewriting = st.toggle("Query Rewriting", value=True)
    use_compression = st.toggle("Contextual Compression", value=True)
    
    st.divider()
    st.markdown("**Strategy Info**")
    info = {
        "fixed_size": "Simple fixed-size chunks. Fast but less accurate.",
        "recursive": "Smart recursive splitting. Best overall performance.",
        "semantic": "Meaning-based splitting. Best faithfulness.",
        "hierarchical": "Parent-child chunks. Best for long context."
    }
    st.info(info[strategy])

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "metrics" in message:
            cols = st.columns(4)
            cols[0].metric("Faithfulness", f"{message['metrics']['faithfulness']:.2f}")
            cols[1].metric("Ans. Relevance", f"{message['metrics']['answer_relevance']:.2f}")
            cols[2].metric("Ctx. Precision", f"{message['metrics']['context_precision']:.2f}")
            cols[3].metric("Ctx. Recall", f"{message['metrics']['context_recall']:.2f}")

if prompt := st.chat_input("Ask about Apple's financials..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = rag_pipeline(
                prompt,
                strategy,
                use_rewriting=use_rewriting,
                use_compression=use_compression
            )
            
            st.markdown(result["response"])
            
            with st.expander("Retrieved Contexts"):
                for i, ctx in enumerate(result["contexts"]):
                    st.markdown(f"**Chunk {i+1}:**")
                    st.markdown(ctx)
                    st.divider()
    
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"],
        "contexts": result["contexts"]
    })