import streamlit as st
from src.retriever import HybridRetriever
from src.generation import RAGChain
import os

st.set_page_config(
    page_title="DOC-CHAT | Enterprise RAG",
    page_icon="🤖",
    layout="wide",
)

# Initialize models
@st.cache_resource(show_spinner=False)
def load_rag_chain():
    retriever = HybridRetriever()
    chain = RAGChain(retriever)
    return chain

# Sidebar for configuration and info
with st.sidebar:
    st.title("⚙️ DOC-CHAT Config")
    st.markdown("---")
    st.markdown(f"**🤖 Model:** `{os.getenv('OLLAMA_MODEL', 'qwen3:8b')}`")
    st.markdown("**🔍 Dense Store:** `FAISS`")
    st.markdown("**⚡ Sparse Store:** `BM25`")
    st.markdown("---")
    st.info(
        "💡 **How to get answers:**\n\n"
        "Currently, only Wikipedia is loaded. To ask about the **Tier-N Supplier Visibility Framework**, "
        "you MUST place the PDF/DOCX containing that information into the `data/` folder, then run:\n\n"
        "`python src/ingest.py`\n\n"
        "Then refresh this page."
    )
    if st.button("🗑️ Clear Chat History", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.rerun()

# Main UI
st.title("🤖 DOC-CHAT AI Assistant")
st.markdown("Ask me anything about your ingested documents!")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 View Retrieved Sources"):
                for i, doc in enumerate(msg["sources"]):
                    st.markdown(f"**Source {i+1}: `{doc.metadata.get('source_filename', 'Unknown')}`**")
                    st.caption(f"Type: {doc.metadata.get('file_type', 'N/A')}")
                    st.info(doc.page_content)

# React to user input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("🧠 Analyzing documents and reasoning..."):
            try:
                chain = load_rag_chain()
                response = chain.invoke(prompt)
                answer = response["answer"]
                sources = response["source_documents"]
                
                st.markdown(answer)
                
                if sources:
                    with st.expander("📚 View Retrieved Sources"):
                        for i, doc in enumerate(sources):
                            st.markdown(f"**Source {i+1}: `{doc.metadata.get('source_filename', 'Unknown')}`**")
                            st.caption(f"Type: {doc.metadata.get('file_type', 'N/A')}")
                            st.info(doc.page_content)
                
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
            except Exception as e:
                st.error(f"Error during generation: {str(e)}")
