"""CLI script to apply Step 1 deterministic rules and evaluate against ground truth."""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluator import evaluate_step1
from src.pipeline import (
    apply_step1_rules,
    compute_step1_summary,
    load_csv_utf8,
    load_tags_json,
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
INPUT_CSV = (
    PROJECT_ROOT / "datasets" / "step1_laptop_size_200" / "inputs_for_devs" / "step1_reviews_200.csv"
)
GT_CSV = (
    PROJECT_ROOT
    / "datasets"
    / "step1_laptop_size_200"
    / "ground_truth_for_eval"
    / "step1_ground_truth_200.csv"
)
TAGS_JSON = APP_DIR / "outputs" / "hydrogen_step1_raw_tags.json"
OUT_PRED_CSV = APP_DIR / "outputs" / "step1_predictions_200.csv"
OUT_SUMMARY_JSON = APP_DIR / "outputs" / "step1_eval_summary.json"
OUT_MISMATCH_CSV = APP_DIR / "outputs" / "step1_mismatches.csv"


def main() -> None:
    df_input = load_csv_utf8(INPUT_CSV)
    tags_by_id = load_tags_json(TAGS_JSON)
    df_pred = apply_step1_rules(df_input, tags_by_id)
    df_pred.to_csv(OUT_PRED_CSV, index=False, encoding="utf-8-sig")

    summary = compute_step1_summary(df_pred)
    gt_df = load_csv_utf8(GT_CSV)
    eval_res = evaluate_step1(df_pred, gt_df)

    eval_res["mismatches_df"].to_csv(OUT_MISMATCH_CSV, index=False, encoding="utf-8-sig")

    report = {
        "prediction_summary": {
            "total_distinct_reviews": summary["total_distinct_reviews"],
            "abc_counts": summary["abc_counts"],
            "abc_pcts": summary["abc_pcts"],
            "size_counts": summary["size_counts"],
            "size_pcts": summary["size_pcts"],
            "explicit_16_count": summary["explicit_16_count"],
            "explicit_16_pct": summary["explicit_16_pct"],
            "model_breakdown": summary["model_breakdown"].to_dict("records"),
        },
        "evaluation": {
            "total_rows": eval_res["total_rows"],
            "format_errors": eval_res["format_errors"],
            "summary_metrics": eval_res["summary_metrics"],
            "model_breakdown": eval_res["model_breakdown"],
            "abc_confusion_matrix": eval_res["abc_confusion_matrix"].to_dict(),
            "proportion_comparison": eval_res["proportion_comparison"].to_dict("records"),
        },
    }
    with open(OUT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== Step 1 Prediction Summary ===")
    print(json.dumps(report["prediction_summary"], ensure_ascii=False, indent=2))
    print("=== Evaluation vs Ground Truth ===")
    print(json.dumps(report["evaluation"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
