import os
import pickle
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

INDEX_DIR = "index"
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "faiss_index")
BM25_INDEX_PATH = os.path.join(INDEX_DIR, "bm25_index.pkl")
CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.pkl")

class HybridRetriever:
    def __init__(self, k=4):
        self.k = k
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        print("Loading FAISS index...")
        self.faiss_store = FAISS.load_local(
            FAISS_INDEX_PATH, 
            self.embeddings, 
            allow_dangerous_deserialization=True
        )
        print("Loading BM25 index...")
        with open(BM25_INDEX_PATH, "rb") as f:
            self.bm25 = pickle.load(f)
        with open(CHUNKS_PATH, "rb") as f:
            self.chunks = pickle.load(f)
            
    def get_relevant_documents(self, query):
        # 1. FAISS dense retrieval
        faiss_results = self.faiss_store.similarity_search_with_score(query, k=self.k*2)
        
        # 2. BM25 sparse retrieval
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # Get top k indices from BM25
        top_n = self.k * 2
        bm25_top_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_n]
        bm25_results = [(self.chunks[i], bm25_scores[i]) for i in bm25_top_indices if bm25_scores[i] > 0]
        
        # 3. Reciprocal Rank Fusion (RRF)
        rrf_score = {}
        
        # RRF formula: 1 / (rank + k_rrf) where k_rrf is typically 60
        k_rrf = 60
        
        # Process FAISS results
        for rank, (doc, _) in enumerate(faiss_results):
            # FAISS returns docs with id? we can use the content as key, or metadata.
            # Using page_content hash as a simple unique identifier
            doc_id = hash(doc.page_content)
            if doc_id not in rrf_score:
                rrf_score[doc_id] = {"doc": doc, "score": 0.0}
            rrf_score[doc_id]["score"] += 1.0 / (rank + 1 + k_rrf)
            
        # Process BM25 results
        for rank, (doc, _) in enumerate(bm25_results):
            doc_id = hash(doc.page_content)
            if doc_id not in rrf_score:
                rrf_score[doc_id] = {"doc": doc, "score": 0.0}
            rrf_score[doc_id]["score"] += 1.0 / (rank + 1 + k_rrf)
            
        # 4. Sort and return top k
        reranked_results = sorted(list(rrf_score.values()), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in reranked_results[:self.k]]

if __name__ == "__main__":
    retriever = HybridRetriever()
    docs = retriever.get_relevant_documents("What is retrieval augmented generation?")
    for i, doc in enumerate(docs):
        print(f"--- Doc {i+1} ---")
        print(doc.page_content[:200])
        print(doc.metadata)
