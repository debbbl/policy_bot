import os
from src.ingestion import PolicyIngestor
from src.retrieval import PolicyRetriever
from src.generation import PolicyGenerator

def main():
    print("Starting Policy Q&A Bot Pipeline...")
    
    if not os.path.exists("data"): 
        print("Data directory not found. Creating 'data' folder...")
        os.makedirs("data")
    
    # 1. Ingest
    print("\n--- PHASE 1: DOCUMENT INGESTION ---")
    ingestor = PolicyIngestor()
    all_chunks = []
    files = [f for f in os.listdir("data") if f.endswith(".pdf")]
    
    if not files:
        print("WARNING: No PDF files found in the 'data' directory. Please add PDFs and try again.")
        return

    for f in files:
        print(f"Parsing structural elements from: {f}...")
        chunks = ingestor.parse_policy(os.path.join("data", f))
        print(f" -> Successfully extracted {len(chunks)} section-aware chunks from {f}.")
        all_chunks.extend(chunks)

    print(f"Total chunks extracted across all documents: {len(all_chunks)}")

    # 2. Vector DB
    print("\n--- PHASE 2: VECTOR DATABASE INDEXING ---")
    retriever = PolicyRetriever()
    retriever.reset_index()  # Prevent duplicate chunks on re-runs
    print("Embedding and adding chunks to Chroma DB... (This may take a moment)")
    retriever.add_to_index(all_chunks)
    print("Indexing complete. Vector database is ready.")

    # 3. Test Q&A
    print("\n--- PHASE 3: RETRIEVAL & GENERATION ---")
    generator = PolicyGenerator()
    test_q = "What is the limit of liability for Trade practices liability under the Queensland electricians optional cover?"
    print(f"User Query: '{test_q}'")
    
    print("Searching for the top relevant clauses in the database...")
    docs = retriever.get_relevant_context(test_q)
    print(f" -> Retrieved {len(docs)} relevant chunks for context.")
    
    print("Sending context and query to local Ollama LLM for generation...")
    answer = generator.generate_answer(test_q, docs)
    
    print("\n========================================")
    print("--- BOT RESPONSE ---")
    print("========================================")
    print(answer)
    print("========================================\n")
    print("Pipeline execution finished successfully.")

if __name__ == "__main__":
    main()