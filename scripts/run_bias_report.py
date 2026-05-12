from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    df = pd.read_csv("phase-b/pairwise_results.csv")

    run1_a_wins = (df["run1_winner"] == "A").sum()
    total = len(df)
    position_bias = run1_a_wins / total if total else 0.0

    df["len_a"] = df["answer_a"].str.len()
    df["len_b"] = df["answer_b"].str.len()
    df["len_diff"] = df["len_b"] - df["len_a"]
    b_wins_when_longer = ((df["winner_after_swap"] == "B") & (df["len_diff"] > 0)).sum()
    b_total_longer = (df["len_diff"] > 0).sum()
    length_bias = b_wins_when_longer / b_total_longer if b_total_longer else 0.0

    metrics = pd.DataFrame({
        "metric": ["position_bias", "length_bias"],
        "value": [position_bias, length_bias],
    })
    metrics.to_csv("phase-b/bias_metrics.csv", index=False)

    plt.figure(figsize=(6, 4))
    plt.bar(["position_bias", "length_bias"], [position_bias, length_bias])
    plt.ylim(0, 1)
    plt.ylabel("Rate")
    plt.title("Judge Bias Indicators")
    Path("phase-b").mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig("phase-b/bias_plot.png")

    report = [
        "# Judge Bias Report",
        "",
        f"- Position bias: A wins as first = {run1_a_wins}/{total} ({position_bias:.1%})",
        f"- Length bias: B wins when longer = {b_wins_when_longer}/{b_total_longer} ({length_bias:.1%})",
        "",
        "## Chart",
        "See the chart in phase-b/bias_plot.png.",
        "",
        "## Mitigation",
        "- Keep swap-and-average to reduce position bias.",
        "- Add a brevity constraint in judge prompt to reduce length bias.",
    ]
    Path("phase-b/judge_bias_report.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
