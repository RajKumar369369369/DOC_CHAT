# DOC-CHAT 📚

DOC-CHAT is an end-to-end Document Question-Answering RAG chatbot powered by local LLMs via Ollama, LangChain, FAISS, and BM25.

## Architecture Overview

The system follows an optimized Retrieval-Augmented Generation (RAG) architecture:
1. **Ingestion**: Documents (`.pdf`, `.docx`, `.csv`) from the `data/` folder and websites from `urls.txt` are parsed using LangChain document loaders.
2. **Chunking**: Text is split into overlapping chunks (1000 characters, 200 overlap) with rich metadata tagged (source file, type, timestamp).
3. **Embedding**: Dense embeddings are generated using the local HuggingFace `all-MiniLM-L6-v2` SentenceTransformers model and stored in a FAISS vector index.
4. **Hybrid Retrieval**: Queries run against the dense FAISS index and a sparse BM25 keyword index. Results are merged using Reciprocal Rank Fusion (RRF) for optimal context retrieval (optimized for < 100ms latency).
5. **Generation**: Top-k documents are passed to the local Ollama LLM (`qwen3:8b` by default) with strict prompting instructions to explicitly cite source files and handle unknowns gracefully.

## Setup Instructions

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Setup Ollama:**
   Ensure Ollama is installed on your system. Pull the desired model (default is `qwen3:8b`):
   ```bash
   ollama pull qwen3:8b
   ```

3. **Environment Setup:**
   The `OLLAMA_MODEL` variable in `.env` dictates which model is used. Ensure it matches your local setup.

## How to Run

### 1. Ingestion
Place your PDF, DOCX, and CSV files in the `data/` folder. Add any websites to `urls.txt`.
Then, build the FAISS and BM25 indices:
```bash
python src/ingest.py
```

### 2. Chat Interface (Streamlit)
Start the DOC-CHAT Streamlit app:
```bash
streamlit run app.py
```

### 3. Benchmark Latency
Run the benchmark script to ensure hybrid retrieval meets the sub-100ms latency target:
```bash
python benchmark_latency.py
```
