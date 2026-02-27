from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

class PolicyRetriever:
    """ChromaDB-backed vector retrieval with relevance score filtering."""

    def __init__(self):
        # Local MiniLM-L6 model for high-efficiency local embedding
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.db = Chroma(
            collection_name="policy_docs", 
            embedding_function=self.embeddings,
            persist_directory="./chroma_db"
        )

    def reset_index(self):
        """Clear collection before re-ingesting to prevent duplicate chunks."""
        self.db.delete_collection()
        self.db = Chroma(
            collection_name="policy_docs",
            embedding_function=self.embeddings,
            persist_directory="./chroma_db"
        )

    def add_to_index(self, chunks):
        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        self.db.add_texts(texts=texts, metadatas=metadatas)

    def get_relevant_context(self, query, k=5):
        """Retrieve top-k chunks with relevance score filtering.
        Filters out low-relevance results to support 'No Answer' behavior."""
        results = self.db.similarity_search_with_relevance_scores(query, k=k)
        # Filter by threshold — poor matches get dropped
        filtered = [(doc, score) for doc, score in results if score >= 0.25]
        if not filtered:
            return [results[0][0]] if results else []
        return [doc for doc, score in filtered]