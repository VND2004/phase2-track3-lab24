import argparse
import json
import sys


def parse_thresholds(items):
    thresholds = {}
    for item in items:
        if "=" not in item:
            continue
        key, val = item.split("=", 1)
        thresholds[key.strip()] = float(val)
    return thresholds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="phase-a/ragas_summary.json")
    parser.add_argument("--threshold", nargs="*", default=[])
    args = parser.parse_args()

    with open(args.summary, "r", encoding="utf-8") as f:
        summary = json.load(f)

    thresholds = parse_thresholds(args.threshold)
    failed = []
    for key, target in thresholds.items():
        if key not in summary:
            continue
        if summary[key] < target:
            failed.append((key, summary[key], target))

    if failed:
        for key, val, target in failed:
            print(f"FAIL {key}: {val:.3f} < {target:.3f}")
        sys.exit(1)

    print("All thresholds passed.")


if __name__ == "__main__":
    main()
