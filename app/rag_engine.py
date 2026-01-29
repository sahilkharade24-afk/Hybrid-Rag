from embedder import SentenceEmbedder
from vector_store import VectorStore
from keyword_search import KeywordSearch
from reranker import Reranker
from config import TOP_K, VECTOR_WEIGHT, KEYWORD_WEIGHT, EMBEDDING_MODEL_NAME
from document_processor import DocumentProcessor
from generator import Generator
import os

class RAGEngine:
    def __init__(self, document_path: str):
        self.doc_processor = DocumentProcessor()
        self.embedder = SentenceEmbedder(model_name=EMBEDDING_MODEL_NAME)
        self.vector_store = None
        self.keyword_search = KeywordSearch()
        self.generator = Generator()
        self.document_path = document_path
        self.documents = []
        
        self.refresh_index()

    def refresh_index(self):
        """Processes documents and rebuilds search indices."""
        self.documents = []
        if os.path.isdir(self.document_path):
            for file in os.listdir(self.document_path):
                if file.endswith(('.txt', '.pdf')):
                    self.documents.extend(self.doc_processor.process_file(os.path.join(self.document_path, file)))
        else:
            self.documents = self.doc_processor.process_file(self.document_path)

        if not self.documents:
            return "No documents found to index."

        # Build Vector Store
        embeddings = self.embedder.embed_documents(self.documents)
        self.vector_store = VectorStore(embeddings)

        # Build Keyword Search
        self.keyword_search = KeywordSearch()
        self.keyword_search.add_documents(self.documents)

        return f"Successfully indexed {len(self.documents)} chunks."

    def query(self, query: str):
        if not self.documents:
            return {"answer": "No documents indexed.", "sources": []}

        # 1. Vector Search
        query_emb = self.embedder.embed_query(query)
        vector_indices = self.vector_store.search([query_emb], top_k=TOP_K)
        
        # 2. Keyword Search
        keyword_results = self.keyword_search.search(query, k=TOP_K)
        
        # 3. Hybrid Scoring & Reranking
        # For simplicity, we'll combine and then rerank
        candidate_docs = list(set([self.documents[i] for i in vector_indices] + [doc for doc, score in keyword_results]))
        
        rerank_scores = self.reranker.rerank(query, candidate_docs)
        ranked_results = sorted(zip(candidate_docs, rerank_scores), key=lambda x: x[1], reverse=True)
        
        top_context = [doc for doc, score in ranked_results[:TOP_K]]
        
        # 4. Generate Answer
        answer = self.generator.generate_answer(query, top_context)
        
        return {
            "answer": answer,
            "sources": ranked_results[:TOP_K]
        }
