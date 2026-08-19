import time
from src.retriever import HybridRetriever

def run_benchmark():
    print("Loading Retriever...")
    retriever = HybridRetriever()
    
    test_queries = [
        "What is retrieval augmented generation?",
        "How do you perform document ingestion?",
        "Explain hybrid retrieval and reciprocal rank fusion.",
        "What are the benefits of using dense vectors over sparse vectors?",
        "Tell me about the history of RAG."
    ]
    
    latencies = []
    
    print("\nStarting latency benchmark for Hybrid Retrieval (Target: < 100ms)...")
    print("-" * 50)
    
    for i, query in enumerate(test_queries):
        start_time = time.perf_counter()
        _ = retriever.get_relevant_documents(query)
        end_time = time.perf_counter()
        
        latency_ms = (end_time - start_time) * 1000
        latencies.append(latency_ms)
        print(f"Query {i+1}: {latency_ms:.2f} ms")
        
    avg_latency = sum(latencies) / len(latencies)
    print("-" * 50)
    print(f"Average Latency: {avg_latency:.2f} ms")
    
    if avg_latency < 100:
        print("[SUCCESS] Target sub-100ms latency met.")
    else:
        print("[WARNING] Target sub-100ms latency not met. Consider optimizing FAISS/BM25 indices or chunk size.")

if __name__ == "__main__":
    run_benchmark()
