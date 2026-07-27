# 🧠 DocuMind AI - Intelligent Document Q&A System

> **Project #5** | Built by **Pranav Tyagi** | Targeting US Remote Positions

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29-red?logo=streamlit)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-orange)](https://langchain.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## 🎯 What is DocuMind AI?

DocuMind AI is a production-ready **RAG (Retrieval-Augmented Generation)** application.
Upload any PDF, TXT, or Markdown document and ask questions about it in natural language.
The AI finds the most relevant sections and generates accurate answers with source citations.

## ✨ Key Features

- 📄 **Multi-format Support** — PDF, TXT, Markdown documents
- 🔍 **Semantic Search** — Finds meaning, not just keywords
- 💬 **Chat History** — Remembers context across questions
- 📎 **Source Citations** — Always shows where answer came from
- 🌐 **REST API** — FastAPI backend with Swagger docs
- 🖥️ **Beautiful UI** — Streamlit chat interface
- 🐳 **Docker Ready** — One command deployment
- 🧪 **Tested** — Pytest unit test coverage

## 🏗️ Architecture

`\
PDF/TXT Upload
     ↓
DocumentLoaderFactory  (PDF/Text routing)
     ↓
RecursiveTextSplitter  (1000 char chunks, 200 overlap)
     ↓
OpenAI Embeddings      (text-embedding-ada-002)
     ↓
ChromaDB               (persistent vector store)
     ↓ [Query time]
Semantic Search        (cosine similarity, top-5)
     ↓
GPT-3.5-turbo          (answer generation)
     ↓
Answer + Sources       (displayed in UI)
`\

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11 |
| LLM | OpenAI GPT-3.5-turbo |
| Embeddings | text-embedding-ada-002 |
| Vector DB | ChromaDB |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Framework | LangChain |
| Logging | Loguru |
| Testing | Pytest |
| Container | Docker |

## 🚀 Quick Start

### 1. Clone the repo
`\ash
git clone https://github.com/pranavtyagi088-coder/DocuMind-AI.git
cd DocuMind-AI
`\

### 2. Create virtual environment
`\ash
python -m venv venv
venv\Scripts\activate  # Windows
`\

### 3. Install dependencies
`\ash
pip install -r requirements.txt
`\

### 4. Add your OpenAI API key
`\ash
# Edit .env file
OPENAI_API_KEY=sk-your-key-here
`\

### 5. Run Streamlit UI
`\ash
streamlit run src/ui/streamlit_app.py
`\

### 6. Run FastAPI (optional)
`\ash
python main.py
# API docs: http://localhost:8000/docs
`\

## 📁 Project Structure

`\
DocuMind-AI/
├── src/
│   ├── ingestion/      # Document loading + splitting
│   ├── embeddings/     # OpenAI embeddings service  
│   ├── vectorstore/    # ChromaDB operations
│   ├── retriever/      # Semantic search
│   ├── llm/            # GPT interaction
│   ├── chains/         # RAG pipeline orchestration
│   ├── api/            # FastAPI endpoints
│   ├── ui/             # Streamlit frontend
│   └── utils/          # Logging + helpers
├── configs/            # Pydantic settings
├── tests/              # Pytest unit tests
├── data/               # Documents + ChromaDB storage
├── main.py             # FastAPI entry point
└── docker-compose.yml  # Container orchestration
`\

## 🧪 Running Tests

`\ash
pytest tests/ -v
`\

## 👨‍💻 About the Developer

**Pranav Tyagi** — Python Developer | AI/ML Enthusiast

- 🔗 GitHub: [pranavtyagi088-coder](https://github.com/pranavtyagi088-coder)
- 📦 This is Project #5 in my portfolio targeting US remote positions

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
