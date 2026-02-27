# Policy Q&A Bot

RAG pipeline for answering questions against insurance policy PDFs with clause-level citations.

## Architecture

```
PDF Documents → Ingestion (section-aware, token-based chunking) → ChromaDB
                                                                     ↓
User Question → Embedding → Similarity Search (score filtered) → LLM → Grounded Answer + Citations
```

| Component | Technology |
|---|---|
| PDF parsing | PyMuPDF |
| Chunk sizing | tiktoken (600-token target, 75-token overlap) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store | ChromaDB (in-process, persistent) |
| LLM | Ollama (`llama3.2:3b`) — pluggable backend |
| Evaluation | Automated 4-axis scorer |

## Setup

```bash
pip install -r requirements.txt
ollama pull llama3.2:3b
```

Place PDF policy documents in the `data/` directory.

## Usage

### Run Pipeline
```bash
python main.py
```

### Batch Evaluation
```bash
python batch_eval.py
```
Produces `evaluation_report.csv` with per-question scores and prints aggregate summary.

## Project Structure

```
policy_bot/
├── main.py               # Pipeline entry point
├── batch_eval.py          # Batch evaluation with automated scoring
├── test_queries.json      # 10 test queries (5 in-domain, 3 near-miss, 2 OOS)
├── DESIGN_NOTES.md        # Design rationale
├── requirements.txt
├── data/                  # Policy PDFs
└── src/
    ├── ingestion.py       # Section-aware PDF parsing & token chunking
    ├── retrieval.py       # ChromaDB retrieval with score filtering
    ├── generation.py      # Pluggable LLM backend & prompt engineering
    └── evaluation.py      # Automated response scoring & metrics
```

## Citation Format

```
Sources: QM8698-1124 QBE Contents Insurance PDS.pdf §Standard Features (Food spoilage), p.40
```

## Out-of-Scope Handling

> "I cannot find a definitive answer in the provided policy wording."
> [Brief explanation + closest related clauses]
