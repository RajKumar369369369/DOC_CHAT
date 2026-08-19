import os
import glob
import pickle
import datetime
from langchain_community.document_loaders import (
    PyPDFLoader, 
    Docx2txtLoader, 
    CSVLoader, 
    WebBaseLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi

DATA_DIR = "data"
INDEX_DIR = "index"
URLS_FILE = "urls.txt"
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "faiss_index")
BM25_INDEX_PATH = os.path.join(INDEX_DIR, "bm25_index.pkl")
CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.pkl")

def load_documents():
    documents = []
    
    # Load local files
    if os.path.exists(DATA_DIR):
        for file_path in glob.glob(os.path.join(DATA_DIR, "*.*")):
            ext = os.path.splitext(file_path)[1].lower()
            loader = None
            if ext == ".pdf":
                loader = PyPDFLoader(file_path)
            elif ext in [".docx", ".doc"]:
                loader = Docx2txtLoader(file_path)
            elif ext == ".csv":
                loader = CSVLoader(file_path)
            
            if loader:
                print(f"Loading {file_path}...")
                docs = loader.load()
                # Add extra metadata
                for doc in docs:
                    doc.metadata["source_filename"] = os.path.basename(file_path)
                    doc.metadata["file_type"] = ext
                    doc.metadata["ingestion_timestamp"] = datetime.datetime.now().isoformat()
                documents.extend(docs)

    # Load URLs
    if os.path.exists(URLS_FILE):
        with open(URLS_FILE, "r") as f:
            urls = [line.strip() for line in f if line.strip()]
        if urls:
            print(f"Loading {len(urls)} URLs...")
            loader = WebBaseLoader(urls)
            url_docs = loader.load()
            for doc in url_docs:
                doc.metadata["source_filename"] = doc.metadata.get("source", "url")
                doc.metadata["file_type"] = "web"
                doc.metadata["ingestion_timestamp"] = datetime.datetime.now().isoformat()
            documents.extend(url_docs)
            
    return documents

def split_documents(documents):
    print("Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")
    return chunks

def build_faiss_index(chunks):
    print("Building FAISS index with SentenceTransformers...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(FAISS_INDEX_PATH)
    print(f"Saved FAISS index to {FAISS_INDEX_PATH}")
    return vectorstore

def build_bm25_index(chunks):
    print("Building BM25 index...")
    # Tokenize chunks for BM25
    tokenized_corpus = [chunk.page_content.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)
        
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
        
    print(f"Saved BM25 index and chunks to {INDEX_DIR}")

def main():
    if not os.path.exists(INDEX_DIR):
        os.makedirs(INDEX_DIR)
        
    documents = load_documents()
    if not documents:
        print("No documents found in data/ or urls.txt")
        return
        
    chunks = split_documents(documents)
    build_faiss_index(chunks)
    build_bm25_index(chunks)
    print("Ingestion complete!")

if __name__ == "__main__":
    main()
