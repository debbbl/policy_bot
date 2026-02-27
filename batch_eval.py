import json
import pandas as pd
from src.retrieval import PolicyRetriever
from src.generation import PolicyGenerator
from src.evaluation import evaluate_response, compute_summary

def run_evaluation():
    try:
        with open('test_queries.json', 'r') as f:
            queries = json.load(f)
    except FileNotFoundError:
        print("Error: 'test_queries.json' not found.")
        return

    retriever = PolicyRetriever()
    generator = PolicyGenerator()
    eval_results = []

    print(f"Evaluating {len(queries)} questions...")
    for q_item in queries:
        qid, qtype = q_item['id'], q_item['type']
        print(f"  [{qid}] ({qtype}) {q_item['question'][:60]}...")

        context = retriever.get_relevant_context(q_item['question'])
        answer = generator.generate_answer(q_item['question'], context)

        # Automated scoring against expected behavior
        scores = evaluate_response(q_item, answer)

        # Collect retrieved sources for traceability
        retrieved = "; ".join(
            f"{d.metadata.get('doc_name','?')} §{d.metadata.get('section','?')} p.{d.metadata.get('page','?')}"
            for d in context
        )

        eval_results.append({
            "ID": qid,
            "Type": qtype,
            "Question": q_item['question'],
            "Response": answer,
            "Retrieved_Sources": retrieved,
            "Citation_Score": scores["citation_score"],
            "Content_Score": scores["content_score"],
            "Semantic_Score": scores["semantic_score"],
            "Fallback_Correct": scores["fallback_correct"],
            "Overall_Grade": scores["overall_grade"],
            "Citation_Detail": scores["citation_detail"],
            "Content_Detail": scores["content_detail"],
            "Fallback_Detail": scores["fallback_detail"],
        })

    # Write detailed CSV report
    df = pd.DataFrame(eval_results)
    df.to_csv("evaluation_report.csv", index=False)
    print("\nDetailed report saved: evaluation_report.csv")

    # Print aggregate summary to console
    summary = compute_summary(eval_results)
    print("\n" + "=" * 55)
    print("  EVALUATION SUMMARY")
    print("=" * 55)
    for cat, metrics in summary.items():
        print(f"\n  [{cat.upper()}]")
        for k, v in metrics.items():
            print(f"    {k:20s}: {v}")
    print("\n" + "=" * 55)

if __name__ == "__main__":
    run_evaluation()