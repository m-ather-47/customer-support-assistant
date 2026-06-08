from __future__ import annotations

import argparse
import json

from support_bot import DATASET_PATH, evaluate_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the customer support assistant.")
    parser.add_argument("--dataset", default=str(DATASET_PATH), help="Path to the customer support CSV.")
    parser.add_argument("--threshold", type=float, default=0.45, help="Confidence threshold for escalation.")
    parser.add_argument("--max-retrieval-rows", type=int, default=1000, help="Rows sampled for retrieval evaluation.")
    args = parser.parse_args()

    metrics = evaluate_pipeline(
        dataset_path=DATASET_PATH if args.dataset == str(DATASET_PATH) else args.dataset,
        confidence_threshold=args.threshold,
        max_retrieval_rows=args.max_retrieval_rows,
    )

    report = metrics.pop("classification_report")
    print(json.dumps(metrics, indent=2))

    weakest = sorted(
        (
            (intent, scores["f1-score"], scores["support"])
            for intent, scores in report.items()
            if isinstance(scores, dict) and "f1-score" in scores
        ),
        key=lambda item: item[1],
    )[:10]

    print("\nLowest intent F1 scores:")
    for intent, f1, support in weakest:
        print(f"- {intent}: f1={f1:.3f}, support={support}")


if __name__ == "__main__":
    main()
