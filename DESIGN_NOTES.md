# Design Notes — Policy Q&A Bot

## 1. Chunking Strategy

**Approach: Section-Aware, Token-Based Chunking**

Insurance policies have structured sections, clauses, and sub-clauses. Our ingestion preserves this:

1. **Structural parsing** — PyMuPDF `get_text("dict")` preserves font metadata (size, bold flags) per span.
2. **Heading detection** — Bold text (`flags & 2` or `flags & 16`) or font size > 11pt are treated as headings.
3. **Heading hierarchy stack** — A stack ordered by font size builds proper `heading_path` (e.g., `"Coverage > Standard Features > Food spoilage"`). When a same-or-higher-level heading appears, lower headings are popped.
4. **Per-chunk clause tracking** — Detects clause numbers (`1.1`, `(a)`, `(iv)`) within each chunk, not just last-seen on the page.
5. **Token-based sizing** — Uses tiktoken (`cl100k_base`) for 600-token chunks with 75-token overlap, keeping chunks within the 400–800 token requirement.
6. **Cross-reference capture** — Detects `"see Section 3.2"` patterns and stores as metadata.

**Metadata per chunk:**
```json
{
  "doc_name": "QM8698-1124 QBE Contents Insurance PDS.pdf",
  "section": "Standard Features",
  "clause_number": "3.2",
  "page": 40,
  "heading_path": "QM8698... > Coverage > Standard Features",
  "cross_references": "3.1, 5.4"
}
```

## 2. Prompt Design

**Model:** `llama3.2:3b` (instruction-tuned chat model via Ollama).

The system prompt uses three strategies:

1. **Constrain** — Explicit rules: answer only from context, never fabricate, mandatory citations. The "Insurance Compliance Auditor" role primes domain precision.
2. **Demonstrate** — Two few-shot examples in the system prompt:
   - Positive: grounded answer with exact citation format
   - Negative: exact fallback phrase, brief explanation, closest clause citation
3. **Enforce** — Citation template: `Sources: [doc_name] §[section] ([clause]), p.[page]`. Negative fallback phrase given verbatim for consistency.

**Pluggable backend** — `LLMBackend` abstract class allows swapping Ollama for OpenAI, HuggingFace, or `MockBackend` for testing without GPU.

## 3. Negative-Question Handling

Three-tier protocol:

| Query Type | Expected Behavior | Mechanism |
|---|---|---|
| **Out-of-scope** | Exact fallback phrase + explanation | Relevance score threshold (0.25) filters poor matches; prompt instructs fallback |
| **Near-miss** | Qualified "No" with exclusion clause cited | Prompt handles related-but-not-definitive contexts |
| **In-domain** | Grounded answer with citations | Standard retrieve → generate → cite flow |

**Pre-generation gate:** If retrieval returns zero documents (all below score threshold), the generator returns the fallback immediately without calling the LLM.

## 4. Evaluation Framework

Automated 4-axis scoring per response:

| Metric | Method | Weight (in-domain / near-miss / OOS) |
|---|---|---|
| **Citation accuracy** | Fuzzy match on doc name, section keyword, page vs. expected | 0.30 / 0.25 / 0.10 |
| **Content coverage** | Keyword extraction from expected_behavior, presence check | 0.30 / 0.25 / 0.10 |
| **Semantic similarity** | Cosine similarity of sentence embeddings (same model as retrieval) | 0.25 / 0.20 / 0.10 |
| **Fallback correctness** | Exact-phrase + exclusion-language detection | 0.15 / 0.30 / 0.70 |

Out-of-scope questions weight fallback at 70% since that's the primary signal. Aggregate metrics are computed per category (in-domain, near-miss, out-of-scope) and overall.
