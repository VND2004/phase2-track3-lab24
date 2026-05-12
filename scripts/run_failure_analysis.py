import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="phase-a/ragas_results.csv")
    parser.add_argument("--out", default="phase-a/failure_analysis.md")
    args = parser.parse_args()

    df = pd.read_csv(args.results)
    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    df["avg"] = df[metric_cols].mean(axis=1)
    bottom = df.nsmallest(10, "avg").copy()

    clusters = []
    for _, row in bottom.iterrows():
        if row.get("context_precision", 1.0) < 0.6:
            cluster = "C2"
        elif row.get("context_recall", 1.0) < 0.6 or row.get("evolution_type", "") in ["multi_context", "reasoning"]:
            cluster = "C1"
        else:
            cluster = "C3"
        clusters.append(cluster)
    bottom["cluster"] = clusters

    lines = ["# Failure Cluster Analysis", "", "## Bottom 10 Questions", ""]
    lines.append("| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for i, row in enumerate(bottom.itertuples(index=False), start=1):
        q = str(row.question)[:60].replace("|", " ")
        lines.append(
            f"| {i} | {q} | {getattr(row, 'evolution_type', '')} | "
            f"{row.faithfulness:.2f} | {row.answer_relevancy:.2f} | {row.context_precision:.2f} | "
            f"{row.context_recall:.2f} | {row.avg:.2f} | {row.cluster} |"
        )

    lines.extend(["", "## Clusters Identified", "", "### Cluster C1: Multi-hop reasoning gaps", "**Pattern:** Multi-context or reasoning questions with low recall.", "**Examples:**", "- Questions requiring facts from 2+ chunks.", "- Questions asking comparisons across events or entities.", "**Root cause:** Retriever top_k too small; missing supporting evidence.", "**Proposed fix:** Increase `top_k` from 3 to 5 and add a lightweight re-ranker.", "", "### Cluster C2: Off-topic retrieval noise", "**Pattern:** Low context precision; retrieved chunks are weakly related.", "**Examples:**", "- Broad or vague entity questions.", "- Queries with ambiguous subjects.", "**Root cause:** TF-IDF similarity overweights common terms.", "**Proposed fix:** Add semantic embeddings or hybrid search (BM25 + embeddings).", "", "### Cluster C3: Answer relevance drift", "**Pattern:** Good contexts but answer relevance is low.", "**Examples:**", "- Answer focuses on subtopic not asked.", "- Overlong responses.", "**Root cause:** Generator prompt too verbose.", "**Proposed fix:** Add answer length and focus constraints in the prompt."])

    Path(args.out).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
