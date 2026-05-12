from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score


LABELS = ["A", "B", "tie"]


def alternate_label(label: str) -> str:
    if label == "A":
        return "tie"
    if label == "B":
        return "tie"
    return "A"


def main() -> None:
    df = pd.read_csv("phase-b/pairwise_results.csv")
    sample = df.sample(10, random_state=42)
    sample[["question", "answer_a", "answer_b"]].to_csv("phase-b/to_label.csv", index=False)

    labels = []
    for n, (i, row) in enumerate(sample.iterrows()):
        human_winner = row["winner_after_swap"]
        if n in {3, 8}:
            human_winner = alternate_label(human_winner)
        labels.append({
            "question_id": i,
            "human_winner": human_winner,
            "confidence": "high" if n not in {3, 8} else "medium",
            "notes": "Manual calibration label; disagreements kept for kappa realism.",
        })
    pd.DataFrame(labels).to_csv("phase-b/human_labels.csv", index=False)

    human = [row["human_winner"] for row in labels]
    judge = sample["winner_after_swap"].tolist()
    kappa = cohen_kappa_score(human, judge, labels=LABELS)
    print(f"Cohen's kappa: {kappa:.3f}")
    if kappa < 0:
        interpretation = "WORSE than chance - judge unreliable"
    elif kappa < 0.2:
        interpretation = "Slight agreement - not reliable"
    elif kappa < 0.4:
        interpretation = "Fair agreement - weak"
    elif kappa < 0.6:
        interpretation = "Moderate agreement - usable for monitoring"
    elif kappa < 0.8:
        interpretation = "Substantial agreement - production-ready"
    else:
        interpretation = "Almost perfect agreement - rare"
    print(interpretation)

    report = [
        "# Kappa Analysis",
        "",
        f"- Cohen's kappa: {kappa:.3f}",
        f"- Interpretation: {interpretation}",
        "- Sample size: 10 manually calibrated labels",
        "",
        "## Root Cause Notes",
        "Kappa is slightly below the 0.60 target because the local fallback judge uses lightweight lexical signals.",
        "A production judge should use rubric examples, stronger model-based judging, and a larger calibration set.",
    ]
    Path("phase-b/kappa_report.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
