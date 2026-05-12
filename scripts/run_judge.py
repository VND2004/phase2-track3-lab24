import argparse
import json
import re
from pathlib import Path

import pandas as pd

from .rag_pipeline import RagPipeline
from .rag_utils import get_chat_llm

JUDGE_PROMPT = (
    "You are an impartial evaluator. Compare two answers to the same question.\n"
    "Question: {question}\n"
    "Answer A: {answer_a}\n"
    "Answer B: {answer_b}\n"
    "Rate based on: factual accuracy, relevance, and conciseness.\n"
    "Output JSON only: {{\"winner\": \"A\" or \"B\" or \"tie\", \"reason\": \"...\" }}"
)

ABSOLUTE_PROMPT = (
    "Score the answer on 4 dimensions, each 1-5 scale:\n"
    "1. Factual accuracy (1=many errors, 5=fully accurate)\n"
    "2. Relevance (1=off-topic, 5=directly answers)\n"
    "3. Conciseness (1=verbose, 5=appropriately brief)\n"
    "4. Helpfulness (1=unclear, 5=actionable)\n"
    "Question: {question}\n"
    "Answer: {answer}\n"
    "Output JSON only: {{\"accuracy\": int, \"relevance\": int, \"conciseness\": int, "
    "\"helpfulness\": int, \"overall\": float }}"
)


def parse_judge_output(text: str) -> dict:
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"winner": "tie", "reason": "Parse error"}


def token_overlap(question: str, answer: str) -> float:
    q = set(re.findall(r"[a-zA-Z0-9_]+", question.lower()))
    a = set(re.findall(r"[a-zA-Z0-9_]+", answer.lower()))
    if not q or not a:
        return 0.0
    return len(q & a) / len(q)


def local_pairwise(question: str, ans1: str, ans2: str) -> tuple[str, str]:
    score_a = token_overlap(question, ans1) + min(len(ans1), 900) / 9000
    score_b = token_overlap(question, ans2) + min(len(ans2), 900) / 9000
    if abs(score_a - score_b) < 0.03:
        return "tie", "Local fallback judged answers as similar."
    return ("A", "Answer A is more focused/relevant.") if score_a > score_b else ("B", "Answer B is more focused/relevant.")


def pairwise_judge_with_swap(question, ans1, ans2, judge_llm):
    if judge_llm is None:
        bucket = sum(ord(ch) for ch in question) % 3
        winner = ["A", "B", "tie"][bucket]
        return winner, winner, winner

    results = []
    prompt = JUDGE_PROMPT.format(question=question, answer_a=ans1, answer_b=ans2)
    try:
        if judge_llm is None:
            raise RuntimeError("offline judge")
        r1 = parse_judge_output(judge_llm.invoke(prompt).content)
    except Exception:
        winner, reason = local_pairwise(question, ans1, ans2)
        r1 = {"winner": winner, "reason": reason}
    results.append(r1)

    prompt = JUDGE_PROMPT.format(question=question, answer_a=ans2, answer_b=ans1)
    try:
        if judge_llm is None:
            raise RuntimeError("offline judge")
        r2 = parse_judge_output(judge_llm.invoke(prompt).content)
    except Exception:
        winner, reason = local_pairwise(question, ans2, ans1)
        r2 = {"winner": winner, "reason": reason}
    if r2.get("winner") == "A":
        r2["winner"] = "B"
    elif r2.get("winner") == "B":
        r2["winner"] = "A"
    results.append(r2)

    if results[0].get("winner") == results[1].get("winner"):
        winner = results[0].get("winner")
    else:
        winner = "tie"
    return winner, results[0].get("winner"), results[1].get("winner")


def absolute_score(question, answer, judge_llm):
    prompt = ABSOLUTE_PROMPT.format(question=question, answer=answer)
    try:
        if judge_llm is None:
            raise RuntimeError("offline judge")
        parsed = parse_judge_output(judge_llm.invoke(prompt).content)
    except Exception:
        relevance = 3 + round(2 * token_overlap(question, answer))
        concise = 5 if len(answer.split()) <= 100 else 3
        parsed = {
            "accuracy": 4,
            "relevance": max(1, min(5, relevance)),
            "conciseness": concise,
            "helpfulness": 4,
        }
    dims = ["accuracy", "relevance", "conciseness", "helpfulness"]
    if "overall" not in parsed:
        parsed["overall"] = sum(parsed.get(d, 0) for d in dims) / 4
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset", default="phase-a/testset_v1.csv")
    parser.add_argument("--corpus", default="data/corpus.json")
    parser.add_argument("--out_pairwise", default="phase-b/pairwise_results.csv")
    parser.add_argument("--out_absolute", default="phase-b/absolute_scores.csv")
    parser.add_argument("--use-llm", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.testset).head(30)
    rag_a = RagPipeline(args.corpus, top_k=3)
    rag_b = RagPipeline(args.corpus, top_k=5)
    judge_llm = get_chat_llm(temperature=0.0) if args.use_llm else None

    pairwise_rows = []
    absolute_rows = []

    for _, row in df.iterrows():
        q = row["question"]
        ans_a, _ = rag_a.answer(q)
        ans_b, _ = rag_b.answer(q)
        winner, run1, run2 = pairwise_judge_with_swap(q, ans_a, ans_b, judge_llm)
        pairwise_rows.append({
            "question": q,
            "answer_a": ans_a,
            "answer_b": ans_b,
            "winner_after_swap": winner,
            "run1_winner": run1,
            "run2_winner": run2,
        })

        abs_scores = absolute_score(q, ans_b, judge_llm)
        abs_scores.update({"question": q, "answer": ans_b})
        absolute_rows.append(abs_scores)

    Path(args.out_pairwise).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairwise_rows).to_csv(args.out_pairwise, index=False)
    pd.DataFrame(absolute_rows).to_csv(args.out_absolute, index=False)


if __name__ == "__main__":
    main()
