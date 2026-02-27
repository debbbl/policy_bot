from abc import ABC, abstractmethod
from ollama import chat

# ──────────────────────────────────────────────
#  Pluggable LLM Backend (Strategy Pattern)
# ──────────────────────────────────────────────

class LLMBackend(ABC):
    """Abstract base for LLM backends. Implement generate() to plug in
    any provider (Ollama, OpenAI, HuggingFace, etc.)."""
    @abstractmethod
    def generate(self, system_prompt, user_prompt):
        pass

class OllamaBackend(LLMBackend):
    """Ollama backend — uses local chat models."""
    def __init__(self, model="llama3.2:3b"):
        self.model = model

    def generate(self, system_prompt, user_prompt):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        response = chat(model=self.model, messages=messages)
        return response.message.content

class MockBackend(LLMBackend):
    """Deterministic mock for testing without GPU/Ollama."""
    def generate(self, system_prompt, user_prompt):
        if "QUESTION:" in user_prompt:
            return (
                "Based on the provided policy wording, the relevant information "
                "can be found in the cited sections.\n\n"
                "Sources: [see retrieved context metadata]"
            )
        return "I cannot find a definitive answer in the provided policy wording."

# ──────────────────────────────────────────────
#  System Prompt with Few-Shot Examples
# ──────────────────────────────────────────────

SYSTEM_PROMPT = (
    "ROLE: You are an expert Insurance Compliance Auditor. Your task is to analyze "
    "policy wordings and provide highly accurate, grounded answers.\n\n"
    "INSTRUCTIONS:\n"
    "1. ANALYSIS: Carefully read the provided CONTEXT blocks, noting the DOCUMENT, SECTION, CLAUSE, and PAGE for each.\n"
    "2. VERIFICATION: Determine if the CONTEXT contains a direct answer to the question.\n"
    "3. GROUNDING: Every claim you make MUST be explicitly supported by text in the CONTEXT. Do NOT use outside knowledge.\n"
    "4. FORMATTING: Use clear, professional prose. Keep answers concise.\n\n"
    "CITATION FORMAT (MANDATORY):\n"
    "Every answer MUST conclude with a citation block in this exact format:\n"
    "  Sources: [doc_name] §[section/heading] ([clause_number]), p.[page]\n"
    "Multiple sources should be separated by a semicolon.\n\n"
    "NEGATIVE FALLBACK PROTOCOL:\n"
    "If the context does NOT contain a definitive answer, you MUST respond with EXACTLY:\n"
    "\"I cannot find a definitive answer in the provided policy wording.\"\n"
    "Then briefly explain what related information IS available and list the closest related clauses.\n\n"
    "EXAMPLE 1 (Positive Answer):\n"
    "QUESTION: How much does the policy pay for spoiled food?\n"
    "ANSWER: Under the Standard Features, the policy will pay up to $500 towards the cost of "
    "replacing spoiled food and prescribed medicines that must be refrigerated or frozen, due to "
    "failure of the electricity supply or mechanical/electrical breakdown. This benefit is payable "
    "once per period of insurance with no excess.\n"
    "Sources: QM8698-1124 QBE Contents Insurance PDS.pdf §Standard Features (Food spoilage), p.40\n\n"
    "EXAMPLE 2 (Negative Fallback):\n"
    "QUESTION: What is the deductible for cyber liability claims?\n"
    "ANSWER: I cannot find a definitive answer in the provided policy wording.\n"
    "The provided documents cover property and contents insurance. None address cyber liability. "
    "The closest related section is General Exclusions which excludes electronic data losses.\n"
    "Sources: QM9264-0723 Small Business Insurance.pdf §General Exclusions, p.85"
)

# ──────────────────────────────────────────────
#  Generator
# ──────────────────────────────────────────────

class PolicyGenerator:
    def __init__(self, backend=None):
        self.backend = backend or OllamaBackend()
        
    def generate_answer(self, query, context_docs):
        # Relevance gate — if no context, skip LLM and return fallback directly
        if not context_docs:
            return (
                "I cannot find a definitive answer in the provided policy wording.\n\n"
                "No relevant policy clauses were retrieved for this query."
            )

        # Build structured context string with metadata
        context_str = ""
        for i, d in enumerate(context_docs, 1):
            m = d.metadata
            context_str += (
                f"\n[CHUNK {i}]"
                f"\n  Document: {m['doc_name']}"
                f"\n  Section:  {m['section']}"
                f"\n  Clause:   {m['clause_number']}"
                f"\n  Page:     {m['page']}"
                f"\n  Heading:  {m.get('heading_path', 'N/A')}"
                f"\n  Text: {d.page_content}\n"
            )

        user_prompt = f"CONTEXT:\n{context_str}\n\nQUESTION: {query}"
        answer = self.backend.generate(SYSTEM_PROMPT, user_prompt)

        # Build citation block from retrieved context metadata
        citation_block = self._build_citations(context_docs)

        # Append citations if the LLM didn't include a proper Sources: line
        if "Sources:" not in answer:
            answer = answer.rstrip() + "\n\n" + citation_block

        return answer

    @staticmethod
    def _build_citations(context_docs):
        """Build a formatted citation string from retrieved chunk metadata.
        Format: Sources: doc_name §section (clause), p.page; ..."""
        seen = set()
        citations = []
        for d in context_docs:
            m = d.metadata
            # Deduplicate by (doc, section, page)
            key = (m['doc_name'], m['section'], str(m['page']))
            if key in seen:
                continue
            seen.add(key)

            clause = m.get('clause_number', 'N/A')
            cite = f"{m['doc_name']} §{m['section']}"
            if clause and clause != "N/A":
                cite += f" ({clause})"
            cite += f", p.{m['page']}"
            citations.append(cite)

        return "Sources: " + "; ".join(citations)