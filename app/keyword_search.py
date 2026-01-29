from rank_bm25 import BM25Okapi
from typing import List, Tuple
import re

class KeywordSearch:
    def __init__(self):
        self.bm25 = None
        self.documents = []

    def _tokenize(self, text: str) -> List[str]:
        # Simple tokenization: lowercase and remove non-alphanumeric characters
        return re.findall(r'\w+', text.lower())

    def add_documents(self, documents: List[str]):
        self.documents.extend(documents)
        tokenized_corpus = [self._tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        if not self.documents or self.bm25 is None:
            return []

        if k > len(self.documents):
            k = len(self.documents)

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top k results
        top_indices = scores.argsort()[-k:][::-1]
        results = [(self.documents[i], float(scores[i])) for i in top_indices if scores[i] > 0]
        return results

