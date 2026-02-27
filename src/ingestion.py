import os
import re
import fitz
import tiktoken

class PolicyIngestor:
    """Section-aware PDF parser with token-based chunking and heading hierarchy."""

    def __init__(self):
        # Clause patterns: "1.", "1.1", "1.1.2", "(a)", "(iv)"
        self.clause_pattern = re.compile(r'^(\d+\.[\d.]*|\([a-z]+\)|\([ivxlc]+\))\s')
        # Cross-reference patterns: "see Section 3.2", "refer to Clause 5"
        self.xref_pattern = re.compile(
            r'(?:see|refer\s+to|under)\s+(?:Section|Clause|Part)\s+([\d]+(?:\.[\d]+)*)',
            re.IGNORECASE
        )
        # Token-accurate counting — spec requires 400-800 tokens per chunk
        self._enc = tiktoken.get_encoding("cl100k_base")

    def parse_policy(self, path):
        doc = fitz.open(path)
        doc_name = os.path.basename(path)
        final_chunks = []

        # Heading hierarchy stack: [(text, font_size), ...]
        heading_stack = []
        current_clause = "N/A"

        for page_num, page in enumerate(doc):
            blocks = page.get_text("dict")["blocks"]
            page_text = ""

            for b in blocks:
                if "lines" not in b: continue
                for l in b["lines"]:
                    for s in l["spans"]:
                        text = s["text"].strip()
                        if not text: continue

                        # Heading detection: bold (flags & 2 or flags & 16) or large font
                        is_bold = bool(s["flags"] & 2) or bool(s["flags"] & 16)
                        is_large = s["size"] > 11
                        if is_bold or is_large:
                            size = s["size"]
                            # Maintain hierarchy — pop headings at same or lower font size
                            while heading_stack and heading_stack[-1][1] <= size:
                                heading_stack.pop()
                            heading_stack.append((text, size))

                        # Clause identification
                        if self.clause_pattern.match(text):
                            current_clause = text.split()[0]

                        page_text += text + " "

            if not page_text.strip():
                continue

            # Build metadata from heading stack
            section = heading_stack[-1][0] if heading_stack else "General"
            heading_path = " > ".join(h[0] for h in heading_stack) if heading_stack else "General"
            xrefs = self.xref_pattern.findall(page_text)

            # Token-aware chunking: 600 tokens target, 75 token overlap
            chunks = self._split_by_tokens(page_text, chunk_size=600, overlap=75)

            for chunk_text in chunks:
                # Per-chunk clause detection
                chunk_clause = current_clause
                cm = self.clause_pattern.search(chunk_text)
                if cm:
                    chunk_clause = cm.group(1).rstrip(".")

                metadata = {
                    "doc_name": doc_name,
                    "section": section,
                    "clause_number": chunk_clause,
                    "page": page_num + 1,
                    "heading_path": f"{doc_name} > {heading_path}",
                    "cross_references": ", ".join(xrefs) if xrefs else ""
                }
                final_chunks.append({"text": chunk_text, "metadata": metadata})

        doc.close()
        return final_chunks

    def _split_by_tokens(self, text, chunk_size=600, overlap=75):
        """Split text into token-bounded chunks with overlap."""
        tokens = self._enc.encode(text)
        if len(tokens) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunks.append(self._enc.decode(tokens[start:end]))
            start += chunk_size - overlap
        return chunks