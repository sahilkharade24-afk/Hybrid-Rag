import faiss
import numpy as np

class VectorStore:
    def __init__(self, embeddings):
        self.embeddings = np.array(embeddings).astype("float32")
        dim = self.embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)

    def search(self, query_embedding, top_k=5):
        D, I = self.index.search(np.array(query_embedding).astype("float32"), top_k)
        return I[0]
