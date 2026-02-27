"""
Evaluation Module — Automated scoring of Policy Q&A Bot responses.
Computes citation accuracy, keyword coverage, semantic similarity,
and negative-fallback correctness against expected behaviors.
"""

import re
from sentence_transformers import SentenceTransformer
from numpy import dot
from numpy.linalg import norm

# Shared embedding model (lazy-loaded)
_embedder = None

def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder

NEGATIVE_FALLBACK = "I cannot find a definitive answer"

# ──────────────────────────────────────────────
#  Individual Scoring Functions
# ──────────────────────────────────────────────

def score_citation(response, expected_cite):
    """Check if the response cites the correct document, section, and page.
    Returns (score 0-1, detail string)."""
    if not expected_cite or expected_cite.lower().startswith("none"):
        return 1.0, "N/A (no citation expected)"

    resp_lower = response.lower()
    matched, total = [], 0

    # Document name match
    doc_match = re.search(r'(QM[\w]+-[\w]+|qbe[\w\s]+\.pdf)', expected_cite, re.I)
    if doc_match:
        total += 1
        doc_frag = doc_match.group(1).lower().split()[0]
        if doc_frag in resp_lower:
            matched.append("doc")

    # Section keyword match
    sec_match = re.search(r'§\s*(.+?)(?:\(|,|p\.|$)', expected_cite)
    if sec_match:
        total += 1
        section_words = [w for w in sec_match.group(1).strip().lower().split() if len(w) > 3]
        if section_words and any(w in resp_lower for w in section_words):
            matched.append("section")

    # Page number match
    page_match = re.search(r'p\.?\s*(\d+)', expected_cite)
    if page_match:
        total += 1
        pnum = page_match.group(1)
        if f"p.{pnum}" in resp_lower or f"p. {pnum}" in resp_lower or f"page {pnum}" in resp_lower:
            matched.append("page")

    score = len(matched) / max(total, 1)
    return round(score, 3), f"{', '.join(matched) if matched else 'none'}/{total}"


def score_content(response, expected_behavior):
    """Check keyword coverage between response and expected behavior.
    Returns (score 0-1, detail string)."""
    if not expected_behavior:
        return 1.0, "N/A"

    stop_words = {
        "must", "the", "that", "and", "for", "are", "but", "not", "you",
        "all", "can", "had", "was", "one", "our", "out", "has", "with",
        "this", "from", "have", "been", "they", "will", "their", "which",
        "would", "about", "state", "answer", "explain", "should", "under",
        "also", "than", "into", "only", "over", "such", "does", "any",
    }
    words = re.findall(r'\b[a-zA-Z$%\d.,]+\b', expected_behavior.lower())
    keywords = list(dict.fromkeys(w for w in words if len(w) > 2 and w not in stop_words))

    if not keywords:
        return 1.0, "N/A"

    resp_lower = response.lower()
    matched = [kw for kw in keywords if kw in resp_lower]
    score = len(matched) / len(keywords)
    return round(score, 3), f"{len(matched)}/{len(keywords)}"


def score_semantic(response, expected_behavior):
    """Cosine similarity between response and expected behavior embeddings.
    Returns score 0-1."""
    if not response or not expected_behavior:
        return 0.0
    try:
        model = _get_embedder()
        embs = model.encode([response[:500], expected_behavior[:500]])
        cos_sim = float(dot(embs[0], embs[1]) / (norm(embs[0]) * norm(embs[1]) + 1e-8))
        return round(max(0.0, cos_sim), 3)
    except Exception:
        return 0.0


def score_fallback(response, qtype):
    """Check if negative fallback was used correctly.
    Returns (correct: bool, detail string)."""
    has_fallback = NEGATIVE_FALLBACK.lower() in response.lower()
    has_refusal = any(p in response.lower() for p in [
        "not covered", "excluded", "does not cover", "is excluded",
        "no,", "you are not covered"
    ])

    if qtype == "out-of-scope":
        if has_fallback:
            return True, "Correctly triggered fallback"
        return False, "MISSED fallback for out-of-scope"

    if qtype == "near-miss":
        if has_fallback or has_refusal:
            return True, "Correctly identified limitation"
        return False, "Should have identified limitation"

    # in-domain: should NOT trigger fallback
    if has_fallback:
        return False, "Incorrectly triggered fallback"
    return True, ""


# ──────────────────────────────────────────────
#  Composite Scorer
# ──────────────────────────────────────────────

def evaluate_response(q_item, response):
    """Score a single question's response. Returns a dict with all metrics."""
    qtype = q_item["type"]
    expected = q_item.get("expected_behavior", "")
    expected_cite = q_item.get("expected_citation", "")

    cite_score, cite_detail = score_citation(response, expected_cite)
    content_score, content_detail = score_content(response, expected)
    sem_score = score_semantic(response, expected)
    fb_correct, fb_detail = score_fallback(response, qtype)

    # Adaptive weighting per question type
    if qtype == "out-of-scope":
        overall = 0.10*cite_score + 0.10*content_score + 0.10*sem_score + 0.70*(1.0 if fb_correct else 0.0)
    elif qtype == "near-miss":
        overall = 0.25*cite_score + 0.25*content_score + 0.20*sem_score + 0.30*(1.0 if fb_correct else 0.0)
    else:  # in-domain
        overall = 0.30*cite_score + 0.30*content_score + 0.25*sem_score + 0.15*(1.0 if fb_correct else 0.0)

    return {
        "citation_score": cite_score,
        "citation_detail": cite_detail,
        "content_score": content_score,
        "content_detail": content_detail,
        "semantic_score": sem_score,
        "fallback_correct": fb_correct,
        "fallback_detail": fb_detail,
        "overall_grade": round(overall, 3),
    }


def compute_summary(results):
    """Compute aggregate metrics from a list of scored results."""
    cats = {"in-domain": [], "near-miss": [], "out-of-scope": []}
    for r in results:
        if r["Type"] in cats:
            cats[r["Type"]].append(r)

    _avg = lambda vals: round(sum(vals)/len(vals), 3) if vals else 0.0
    summary = {}
    for cat, items in cats.items():
        if not items:
            continue
        summary[cat] = {
            "count": len(items),
            "avg_citation": _avg([i["citation_score"] for i in items]),
            "avg_content": _avg([i["content_score"] for i in items]),
            "avg_semantic": _avg([i["semantic_score"] for i in items]),
            "fallback_accuracy": _avg([1.0 if i["fallback_correct"] else 0.0 for i in items]),
            "avg_overall": _avg([i["overall_grade"] for i in items]),
        }

    all_scores = [r["overall_grade"] for r in results]
    summary["TOTAL"] = {
        "count": len(results),
        "avg_overall": _avg(all_scores),
        "min": round(min(all_scores), 3) if all_scores else 0,
        "max": round(max(all_scores), 3) if all_scores else 0,
    }
    return summary
