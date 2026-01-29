from rag_engine import RAGEngine
import os

def test_rag():
    print("Initializing RAG Engine...")
    # Using the sample data
    engine = RAGEngine(document_path="data/docs.txt")
    
    query = "What does RAG stand for?"
    print(f"Querying: {query}")
    
    # We might not have a valid API key for generation, so we check if it fails gracefully
    try:
        response = engine.query(query)
        print("\n--- Answer ---")
        print(response["answer"])
        print("\n--- Sources ---")
        for doc, score in response["sources"]:
            print(f"[{score:.4f}] {doc[:100]}...")
    except Exception as e:
        print(f"Query failed: {e}")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    if not os.path.exists("data/docs.txt"):
        with open("data/docs.txt", "w") as f:
            f.write("RAG stands for Retrieval Augmented Generation.\nHybrid RAG combines vector and keyword search.")
            
    test_rag()
