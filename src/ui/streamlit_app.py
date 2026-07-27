# src/ui/streamlit_app.py
# Author: Pranav Tyagi
# Complete chat interface with document upload and Q&A

import streamlit as st
import sys
import os

# Ensure project root is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.chains.rag_chain import RAGChain
from src.utils.logger import app_logger

# Page config - must be first Streamlit call
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 20px;
    }
    .source-badge {
        background: #e8f4fd;
        border: 1px solid #3498db;
        border-radius: 5px;
        padding: 3px 8px;
        font-size: 12px;
        color: #2980b9;
        margin: 2px;
        display: inline-block;
    }
    .stat-box {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 10px;
        text-align: center;
        border: 1px solid #dee2e6;
    }
</style>
""", unsafe_allow_html=True)


def init_session():
    """Initialize session state variables on first load."""
    if "rag" not in st.session_state:
        st.session_state.rag = RAGChain()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "uploaded_docs" not in st.session_state:
        st.session_state.uploaded_docs = []


def main():
    init_session()
    rag: RAGChain = st.session_state.rag

    # === Header ===
    st.markdown("""
    <div class="main-header">
        <h1>🧠 DocuMind AI</h1>
        <p>Intelligent Document Q&A System | Built by <strong>Pranav Tyagi</strong></p>
    </div>
    """, unsafe_allow_html=True)

    # === Sidebar ===
    with st.sidebar:
        st.header("📁 Document Upload")

        uploaded_file = st.file_uploader(
            "Upload your document",
            type=["pdf", "txt", "md"],
            help="Supports PDF, TXT, and Markdown files"
        )

        if uploaded_file:
            if st.button("🚀 Process Document", type="primary", use_container_width=True):
                with st.spinner("Processing... This may take a moment..."):
                    try:
                        # Save uploaded file temporarily
                        import tempfile
                        ext = os.path.splitext(uploaded_file.name)[1]
                        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                            tmp.write(uploaded_file.read())
                            tmp_path = tmp.name

                        result = rag.ingest_document(tmp_path)
                        os.unlink(tmp_path)

                        if result.get("status") == "success":
                            st.success(f"✅ {uploaded_file.name} processed!")
                            st.info(f"📊 {result.get('chunks_created', 0)} chunks created")
                            if uploaded_file.name not in st.session_state.uploaded_docs:
                                st.session_state.uploaded_docs.append(uploaded_file.name)
                        else:
                            st.error(f"❌ {result.get('message', 'Processing failed')}")

                    except Exception as e:
                        st.error(f"Error: {str(e)}")

        # Loaded documents list
        if st.session_state.uploaded_docs:
            st.markdown("### 📚 Loaded Documents")
            for doc in st.session_state.uploaded_docs:
                st.markdown(f"✅ {doc}")

        # System stats
        st.markdown("---")
        st.markdown("### 📊 System Stats")
        status = rag.get_system_status()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Chunks", status.get("total_chunks", 0))
        with col2:
            st.metric("Messages", len(st.session_state.messages))

        st.markdown("---")

        # Action buttons
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            rag.clear_history()
            st.rerun()

        if st.button("🔄 Reset All", use_container_width=True):
            rag.store.clear_collection()
            st.session_state.messages = []
            st.session_state.uploaded_docs = []
            rag.clear_history()
            st.rerun()

        st.markdown("---")
        st.markdown("🔗 [GitHub](https://github.com/pranavtyagi088-coder)")
        st.markdown("👨‍💻 **Pranav Tyagi** | Project #5")

    # === Main Chat Area ===
    if not st.session_state.uploaded_docs:
        st.info("👈 Please upload a document from the sidebar to get started!")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📎 Sources"):
                    for src in message["sources"]:
                        st.markdown(f'<span class="source-badge">📄 {src}</span>', unsafe_allow_html=True)

    # Chat input
    if prompt := st.chat_input("Ask anything about your document..."):
        if not st.session_state.uploaded_docs:
            st.warning("⚠️ Please upload a document first!")
        else:
            # Show user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Generate and show AI response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = rag.ask(prompt)
                    answer = result["answer"]
                    sources = result.get("sources", [])

                st.markdown(answer)

                if sources:
                    with st.expander(f"📎 Sources ({len(sources)} found)"):
                        for src in sources:
                            st.markdown(f'<span class="source-badge">📄 {src}</span>', unsafe_allow_html=True)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })


if __name__ == "__main__":
    main()
