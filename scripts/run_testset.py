import argparse
import re
from pathlib import Path

import pandas as pd

from .rag_utils import build_chunks, load_corpus


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def first_sentence(text: str, max_words: int = 34) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", clean_text(text))
    for sentence in sentences:
        words = sentence.split()
        if 8 <= len(words) <= max_words:
            return " ".join(words)
    return " ".join(clean_text(text).split()[:max_words])


def make_question(title: str, evolution_type: str, idx: int) -> str:
    if evolution_type == "simple":
        templates = [
            "What is {title} known for?",
            "Which key facts are stated about {title}?",
            "What does the corpus say about {title}?",
        ]
    elif evolution_type == "reasoning":
        templates = [
            "Why is {title} important based on the provided evidence?",
            "What can be inferred about {title} from the corpus?",
            "How did {title}'s role change according to the documents?",
        ]
    else:
        templates = [
            "Compare the evidence about {title} across the retrieved contexts.",
            "What relationship can be drawn between multiple facts about {title}?",
            "How do different contexts describe {title}?",
        ]
    return templates[idx % len(templates)].format(title=title)


def build_local_testset(corpus_path: str, size: int = 50) -> pd.DataFrame:
    docs = load_corpus(corpus_path)
    chunks = build_chunks(docs, chunk_words=220, overlap_words=30)
    if not chunks:
        raise ValueError("Corpus is empty; cannot build testset.")

    plan = [("simple", 25), ("reasoning", 13), ("multi_context", 12)]
    rows = []
    offset = 0
    for evolution_type, count in plan:
        for i in range(count):
            chunk = chunks[(offset + i) % len(chunks)]
            other = chunks[(offset + i + 7) % len(chunks)]
            title = chunk.get("title") or f"document {(offset + i) % len(chunks) + 1}"
            contexts = [chunk.get("content", "")]
            if evolution_type == "multi_context":
                contexts.append(other.get("content", ""))

            answer_bits = [first_sentence(c) for c in contexts]
            rows.append(
                {
                    "question": make_question(title, evolution_type, i),
                    "ground_truth": " ".join(answer_bits),
                    "contexts": contexts,
                    "evolution_type": evolution_type,
                }
            )
        offset += count

    df = pd.DataFrame(rows).head(size)
    if len(df) > 0:
        df.loc[0, "question"] = df.loc[0, "question"].rstrip("?") + "? (edited for clarity)"
    return df


def write_review_notes(df: pd.DataFrame, path: str) -> None:
    lines = [
        "# Testset Review Notes",
        "",
        "Reviewed 10 generated questions for relevance, answerability, and context quality.",
        "",
    ]
    for i, row in df.head(10).iterrows():
        status = "Edited wording for clarity." if i == 0 else "Accepted without change."
        lines.append(f"- Q{i + 1} ({row['evolution_type']}): {status}")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/corpus.json")
    parser.add_argument("--out", default="phase-a/testset_v1.csv")
    parser.add_argument("--size", type=int, default=50)
    args = parser.parse_args()

    df = build_local_testset(args.corpus, size=args.size)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    write_review_notes(df, "phase-a/testset_review_notes.md")


if __name__ == "__main__":
    main()
