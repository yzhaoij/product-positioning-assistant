"""Evaluation engine comparing predictions against ground truth CSVs."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from .specs import (
    BOOL_STRINGS,
    STEP1_ABC_LABELS,
    STEP1_SIZE_NEEDS,
    STEP2_FIT_LABELS,
    STEP2_SIZE_NEEDS,
    STEP3_FEATURE_COLS,
    STEP3_FEATURE_LABELS_ZH,
)


def evaluate_step1(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> Dict[str, Any]:
    """Compare Step 1 predictions with ground truth and return metrics + mismatch table."""
    pred_merge_cols = [
        c
        for c in [
            "review_id",
            "product_title",
            "review_title",
            "review_text",
            "step1_abc_label",
            "buyer_laptop_size_need",
            "is_16_inch_explicit",
        ]
        if c in pred_df.columns
    ]
    merged = gt_df.merge(
        pred_df[pred_merge_cols],
        on="review_id",
        how="left",
        suffixes=("_gt", "_pred"),
    )

    total = len(merged)
    format_errors = {
        "missing_rows": int(merged["step1_abc_label_pred"].isna().sum()),
        "invalid_abc": int((~merged["step1_abc_label_pred"].isin(STEP1_ABC_LABELS)).sum()),
        "invalid_size_need": int((~merged["buyer_laptop_size_need_pred"].isin(STEP1_SIZE_NEEDS)).sum()),
        "invalid_16_bool": int(
            (~merged["is_16_inch_explicit_pred"].astype(str).str.upper().isin(BOOL_STRINGS)).sum()
        ),
    }

    merged["is_16_inch_explicit_gt_norm"] = merged["is_16_inch_explicit_gt"].astype(str).str.upper()
    merged["is_16_inch_explicit_pred_norm"] = merged["is_16_inch_explicit_pred"].astype(str).str.upper()

    merged["match_abc"] = merged["step1_abc_label_gt"] == merged["step1_abc_label_pred"]
    merged["match_size"] = merged["buyer_laptop_size_need_gt"] == merged["buyer_laptop_size_need_pred"]
    merged["match_16"] = merged["is_16_inch_explicit_gt_norm"] == merged["is_16_inch_explicit_pred_norm"]
    merged["match_all"] = merged["match_abc"] & merged["match_size"] & merged["match_16"]

    abc_acc = float(merged["match_abc"].mean())
    size_acc = float(merged["match_size"].mean())
    bool16_acc = float(merged["match_16"].mean())
    all_acc = float(merged["match_all"].mean())

    model_breakdown = []
    for model_name, grp in merged.groupby("target_model"):
        model_breakdown.append(
            {
                "target_model": model_name,
                "count": int(len(grp)),
                "abc_accuracy": round(float(grp["match_abc"].mean()) * 100, 2),
                "size_need_accuracy": round(float(grp["match_size"].mean()) * 100, 2),
                "joint_exact_accuracy": round(float(grp["match_all"].mean()) * 100, 2),
                "abc_errors": int((~grp["match_abc"]).sum()),
            }
        )

    abc_cm = pd.crosstab(
        merged["step1_abc_label_gt"],
        merged["step1_abc_label_pred"],
        rownames=["Ground Truth"],
        colnames=["Predicted"],
        dropna=False,
    ).reindex(index=list(STEP1_ABC_LABELS), columns=list(STEP1_ABC_LABELS), fill_value=0)

    size_cm = pd.crosstab(
        merged["buyer_laptop_size_need_gt"],
        merged["buyer_laptop_size_need_pred"],
        rownames=["Ground Truth"],
        colnames=["Predicted"],
        dropna=False,
    ).reindex(index=list(STEP1_SIZE_NEEDS), columns=list(STEP1_SIZE_NEEDS), fill_value=0)

    proportion_rows: List[Dict[str, Any]] = []
    for label in STEP1_ABC_LABELS:
        gt_cnt = int((merged["step1_abc_label_gt"] == label).sum())
        pred_cnt = int((merged["step1_abc_label_pred"] == label).sum())
        proportion_rows.append(
            {
                "metric_group": "step1_abc_label",
                "label": label,
                "gt_count": gt_cnt,
                "pred_count": pred_cnt,
                "gt_pct": round(gt_cnt / total * 100, 2),
                "pred_pct": round(pred_cnt / total * 100, 2),
                "abs_pct_diff": round(abs(pred_cnt - gt_cnt) / total * 100, 2),
            }
        )
    for label in STEP1_SIZE_NEEDS:
        gt_cnt = int((merged["buyer_laptop_size_need_gt"] == label).sum())
        pred_cnt = int((merged["buyer_laptop_size_need_pred"] == label).sum())
        proportion_rows.append(
            {
                "metric_group": "buyer_laptop_size_need",
                "label": label,
                "gt_count": gt_cnt,
                "pred_count": pred_cnt,
                "gt_pct": round(gt_cnt / total * 100, 2),
                "pred_pct": round(pred_cnt / total * 100, 2),
                "abs_pct_diff": round(abs(pred_cnt - gt_cnt) / total * 100, 2),
            }
        )

    mismatch_cols = [
        "review_id",
        "target_model",
        "product_title",
        "review_title",
        "review_text",
        "step1_abc_label_pred",
        "step1_abc_label_gt",
        "buyer_laptop_size_need_pred",
        "buyer_laptop_size_need_gt",
        "is_16_inch_explicit_pred_norm",
        "is_16_inch_explicit_gt_norm",
        "review_bag_fit_outcome",
        "evidence_note",
    ]
    available_mismatch_cols = [c for c in mismatch_cols if c in merged.columns]
    mismatches_df = merged.loc[~merged["match_all"], available_mismatch_cols].copy()
    mismatches_df = mismatches_df.rename(
        columns={
            "is_16_inch_explicit_pred_norm": "is_16_inch_explicit_pred",
            "is_16_inch_explicit_gt_norm": "is_16_inch_explicit_gt",
        }
    )

    return {
        "total_rows": total,
        "format_errors": format_errors,
        "summary_metrics": {
            "step1_abc_accuracy_pct": round(abc_acc * 100, 2),
            "buyer_laptop_size_accuracy_pct": round(size_acc * 100, 2),
            "is_16_inch_accuracy_pct": round(bool16_acc * 100, 2),
            "joint_all_3_accuracy_pct": round(all_acc * 100, 2),
            "correct_abc_count": int(merged["match_abc"].sum()),
            "correct_size_count": int(merged["match_size"].sum()),
            "correct_16_count": int(merged["match_16"].sum()),
            "correct_all_3_count": int(merged["match_all"].sum()),
            "mismatch_count": int((~merged["match_all"]).sum()),
        },
        "model_breakdown": model_breakdown,
        "abc_confusion_matrix": abc_cm,
        "size_confusion_matrix": size_cm,
        "proportion_comparison": pd.DataFrame(proportion_rows),
        "mismatches_df": mismatches_df,
    }


def evaluate_step2_or_step3(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    include_step3_features: bool = False,
) -> Dict[str, Any]:
    """Compare Step 2 or Step 3 predictions against ground truth."""
    target_cols = [
        "mentions_laptop_size",
        "buyer_laptop_size_need",
        "is_16_inch_explicit",
        "fit_for_standard_15in",
    ]
    if include_step3_features:
        target_cols.extend(STEP3_FEATURE_COLS)

    pred_merge_cols = [
        c
        for c in ["review_id", "product_title", "review_title", "review_text"] + target_cols
        if c in pred_df.columns
    ]
    merged = gt_df.merge(
        pred_df[pred_merge_cols],
        on="review_id",
        how="left",
        suffixes=("_gt", "_pred"),
    )
    total = len(merged)

    format_errors = {
        "missing_rows": int(merged["buyer_laptop_size_need_pred"].isna().sum()),
        "invalid_mentions": int(
            (~merged["mentions_laptop_size_pred"].astype(str).str.upper().isin(BOOL_STRINGS)).sum()
        ),
        "invalid_size_need": int((~merged["buyer_laptop_size_need_pred"].isin(STEP2_SIZE_NEEDS)).sum()),
        "invalid_16_bool": int(
            (~merged["is_16_inch_explicit_pred"].astype(str).str.upper().isin(BOOL_STRINGS)).sum()
        ),
        "invalid_fit": int((~merged["fit_for_standard_15in_pred"].isin(STEP2_FIT_LABELS)).sum()),
    }

    column_metrics: List[Dict[str, Any]] = []
    match_all = pd.Series(True, index=merged.index)
    for col in target_cols:
        if col in ("buyer_laptop_size_need", "fit_for_standard_15in"):
            gt_val = merged[f"{col}_gt"].astype(str).str.strip()
            pred_val = merged[f"{col}_pred"].astype(str).str.strip()
        else:
            gt_val = merged[f"{col}_gt"].astype(str).str.strip().str.upper()
            pred_val = merged[f"{col}_pred"].astype(str).str.strip().str.upper()
        matched = gt_val == pred_val
        match_all = match_all & matched
        column_metrics.append(
            {
                "column": col,
                "label_zh": STEP3_FEATURE_LABELS_ZH.get(col, col),
                "correct_count": int(matched.sum()),
                "accuracy_pct": round(float(matched.mean()) * 100, 2),
            }
        )

    proportion_rows: List[Dict[str, Any]] = []
    for label in STEP2_SIZE_NEEDS:
        gt_cnt = int((merged["buyer_laptop_size_need_gt"] == label).sum())
        pred_cnt = int((merged["buyer_laptop_size_need_pred"] == label).sum())
        proportion_rows.append(
            {
                "metric_group": "buyer_laptop_size_need",
                "label": label,
                "gt_count": gt_cnt,
                "pred_count": pred_cnt,
                "gt_pct": round(gt_cnt / total * 100, 2),
                "pred_pct": round(pred_cnt / total * 100, 2),
                "abs_pct_diff": round(abs(pred_cnt - gt_cnt) / total * 100, 2),
            }
        )
    for label in STEP2_FIT_LABELS:
        gt_cnt = int((merged["fit_for_standard_15in_gt"] == label).sum())
        pred_cnt = int((merged["fit_for_standard_15in_pred"] == label).sum())
        proportion_rows.append(
            {
                "metric_group": "fit_for_standard_15in",
                "label": label,
                "gt_count": gt_cnt,
                "pred_count": pred_cnt,
                "gt_pct": round(gt_cnt / total * 100, 2),
                "pred_pct": round(pred_cnt / total * 100, 2),
                "abs_pct_diff": round(abs(pred_cnt - gt_cnt) / total * 100, 2),
            }
        )
    if include_step3_features:
        for col in STEP3_FEATURE_COLS:
            gt_cnt = int((merged[f"{col}_gt"].astype(str).str.strip() == "1").sum())
            pred_cnt = int((merged[f"{col}_pred"].astype(str).str.strip() == "1").sum())
            proportion_rows.append(
                {
                    "metric_group": "step3_feature",
                    "label": f"{col} ({STEP3_FEATURE_LABELS_ZH[col]})",
                    "gt_count": gt_cnt,
                    "pred_count": pred_cnt,
                    "gt_pct": round(gt_cnt / total * 100, 2),
                    "pred_pct": round(pred_cnt / total * 100, 2),
                    "abs_pct_diff": round(abs(pred_cnt - gt_cnt) / total * 100, 2),
                }
            )

    mismatch_cols = [
        c
        for c in [
            "review_id",
            "product_title",
            "review_title",
            "review_text",
            "mentions_laptop_size_pred",
            "mentions_laptop_size_gt",
            "buyer_laptop_size_need_pred",
            "buyer_laptop_size_need_gt",
            "fit_for_standard_15in_pred",
            "fit_for_standard_15in_gt",
            "evidence_note",
        ]
        if c in merged.columns
    ]
    mismatches_df = merged.loc[~match_all, mismatch_cols].copy()

    col_df = pd.DataFrame(column_metrics)
    mean_col_acc = round(float(col_df["accuracy_pct"].mean()), 2) if len(col_df) else 0.0

    return {
        "total_rows": total,
        "format_errors": format_errors,
        "mean_column_accuracy_pct": mean_col_acc,
        "joint_exact_count": int(match_all.sum()),
        "joint_exact_accuracy_pct": round(float(match_all.mean()) * 100, 2),
        "mismatch_count": int((~match_all).sum()),
        "column_metrics_df": col_df,
        "proportion_comparison": pd.DataFrame(proportion_rows),
        "mismatches_df": mismatches_df,
    }
