"""End-to-end deterministic pipeline, summary stats, and positioning audit logic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .specs import (
    COMPETITOR_BENCHMARK_SPECS,
    INTERNAL_PRODUCT_SPECS,
    STEP1_ABC_LABELS,
    STEP1_SIZE_NEEDS,
    STEP2_FIT_LABELS,
    STEP2_SIZE_NEEDS,
    STEP3_FEATURE_COLS,
    STEP3_FEATURE_LABELS_ZH,
    derive_fit_for_standard_15in,
    derive_is_16_inch_explicit,
    derive_step1_abc_label,
    normalize_bool_str,
)


def load_csv_utf8(path: Path | str) -> pd.DataFrame:
    """Load CSV cleanly preserving string columns."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def load_tags_json(path: Path | str) -> Dict[str, Dict[str, Any]]:
    """Load precomputed semantic tags JSON keyed by review_id."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return {str(item["review_id"]): item for item in payload}
    if isinstance(payload, dict):
        return {str(k): v for k, v in payload.items()}
    raise ValueError(f"Unsupported tags JSON structure in {path}")


def apply_step1_rules(
    df_input: pd.DataFrame,
    tags_by_id: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    """Fill Step 1 output columns deterministically from LLM size-need tags and target_model."""
    df = df_input.copy()
    abc_col: List[str] = []
    size_col: List[str] = []
    is16_col: List[str] = []

    for _, row in df.iterrows():
        rid = str(row["review_id"])
        if rid not in tags_by_id:
            raise KeyError(f"Missing semantic tag for review_id={rid}")
        tag = tags_by_id[rid]
        size_need = str(tag["buyer_laptop_size_need"]).strip()
        if size_need not in STEP1_SIZE_NEEDS:
            raise ValueError(f"Invalid Step 1 size_need={size_need!r} for {rid}")
        target_model = str(row["target_model"])
        abc_label = derive_step1_abc_label(size_need, target_model)
        is16_label = derive_is_16_inch_explicit(size_need)

        size_col.append(size_need)
        is16_col.append(is16_label)
        abc_col.append(abc_label)

    df["step1_abc_label"] = abc_col
    df["buyer_laptop_size_need"] = size_col
    df["is_16_inch_explicit"] = is16_col
    return df


def apply_step2_or_step3_rules(
    df_input: pd.DataFrame,
    tags_by_id: Dict[str, Dict[str, Any]],
    include_step3_features: bool = False,
) -> pd.DataFrame:
    """Fill Step 2 (4 cols) or Step 3 (11 cols) deterministically from semantic tags."""
    df = df_input.copy()
    mentions_col: List[str] = []
    size_col: List[str] = []
    is16_col: List[str] = []
    fit_col: List[str] = []
    feat_cols: Dict[str, List[str]] = {c: [] for c in STEP3_FEATURE_COLS}

    for _, row in df.iterrows():
        rid = str(row["review_id"])
        if rid not in tags_by_id:
            raise KeyError(f"Missing semantic tag for review_id={rid}")
        tag = tags_by_id[rid]
        size_need = str(tag["buyer_laptop_size_need"]).strip()
        if size_need not in STEP2_SIZE_NEEDS:
            raise ValueError(f"Invalid Step 2/3 size_need={size_need!r} for {rid}")
        mentions = normalize_bool_str(tag["mentions_laptop_size"])
        target_model = str(row.get("target_model") or 'Model_A_Standard_20L (max 15.0")')
        fit_label = derive_fit_for_standard_15in(size_need, target_model)
        if fit_label not in STEP2_FIT_LABELS:
            raise ValueError(f"Invalid fit label {fit_label!r} for {rid}")

        mentions_col.append(mentions)
        size_col.append(size_need)
        is16_col.append(derive_is_16_inch_explicit(size_need))
        fit_col.append(fit_label)

        if include_step3_features:
            for col in STEP3_FEATURE_COLS:
                val = int(tag.get(col, 0))
                feat_cols[col].append("1" if val == 1 else "0")

    df["mentions_laptop_size"] = mentions_col
    df["buyer_laptop_size_need"] = size_col
    df["is_16_inch_explicit"] = is16_col
    df["fit_for_standard_15in"] = fit_col
    if include_step3_features:
        for col in STEP3_FEATURE_COLS:
            df[col] = feat_cols[col]
    return df


def compute_step1_summary(df_pred: pd.DataFrame) -> Dict[str, Any]:
    """Deterministically count distinct review_id frequencies and proportions for Step 1."""
    unique_df = df_pred.drop_duplicates(subset=["review_id"], keep="first")
    total = len(unique_df)

    abc_counts = {
        label: int((unique_df["step1_abc_label"] == label).sum()) for label in STEP1_ABC_LABELS
    }
    size_counts = {
        label: int((unique_df["buyer_laptop_size_need"] == label).sum()) for label in STEP1_SIZE_NEEDS
    }
    explicit_16_count = int((unique_df["is_16_inch_explicit"] == "TRUE").sum())

    model_rows: List[Dict[str, Any]] = []
    for model_name, grp in unique_df.groupby("target_model"):
        n = len(grp)
        row: Dict[str, Any] = {"target_model": model_name, "total": n}
        for label in STEP1_ABC_LABELS:
            cnt = int((grp["step1_abc_label"] == label).sum())
            row[f"count_{label}"] = cnt
            row[f"pct_{label}"] = round(cnt / n * 100, 2) if n else 0.0
        cnt_16 = int((grp["is_16_inch_explicit"] == "TRUE").sum())
        row["count_16_inch"] = cnt_16
        row["pct_16_inch"] = round(cnt_16 / n * 100, 2) if n else 0.0
        model_rows.append(row)

    return {
        "total_distinct_reviews": total,
        "abc_counts": abc_counts,
        "abc_pcts": {k: round(v / total * 100, 2) if total else 0.0 for k, v in abc_counts.items()},
        "size_counts": size_counts,
        "size_pcts": {k: round(v / total * 100, 2) if total else 0.0 for k, v in size_counts.items()},
        "explicit_16_count": explicit_16_count,
        "explicit_16_pct": round(explicit_16_count / total * 100, 2) if total else 0.0,
        "model_breakdown": pd.DataFrame(model_rows),
    }


def compute_step2_or_step3_summary(
    df_pred: pd.DataFrame,
    include_step3_features: bool = False,
) -> Dict[str, Any]:
    """Deterministically count distinct review_id stats for Step 2 / Step 3."""
    unique_df = df_pred.drop_duplicates(subset=["review_id"], keep="first")
    total = len(unique_df)

    size_counts = {
        label: int((unique_df["buyer_laptop_size_need"] == label).sum()) for label in STEP2_SIZE_NEEDS
    }
    fit_counts = {
        label: int((unique_df["fit_for_standard_15in"] == label).sum()) for label in STEP2_FIT_LABELS
    }
    summary: Dict[str, Any] = {
        "total_distinct_reviews": total,
        "mentions_laptop_size_true": int((unique_df["mentions_laptop_size"] == "TRUE").sum()),
        "explicit_16_count": int((unique_df["is_16_inch_explicit"] == "TRUE").sum()),
        "size_counts": size_counts,
        "fit_counts": fit_counts,
    }
    if include_step3_features:
        feat_rows = []
        for col in STEP3_FEATURE_COLS:
            cnt = int((unique_df[col].astype(str) == "1").sum())
            feat_rows.append(
                {
                    "feature_key": col,
                    "feature_name_zh": STEP3_FEATURE_LABELS_ZH[col],
                    "mention_count": cnt,
                    "mention_pct": round(cnt / total * 100, 2) if total else 0.0,
                }
            )
        summary["feature_ranking"] = pd.DataFrame(feat_rows).sort_values(
            by="mention_count", ascending=False
        )
    return summary


def build_positioning_review_table(
    df_pred: pd.DataFrame,
    selected_model: str,
    tags_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Build the cross-functional Selling Point Review Table for the chosen internal model."""
    unique_df = df_pred.drop_duplicates(subset=["review_id"], keep="first")
    total = len(unique_df)
    spec_bundle = INTERNAL_PRODUCT_SPECS[selected_model]
    verified_claims: Dict[str, Dict[str, str]] = spec_bundle["verified_claims"]  # type: ignore[assignment]

    def sample_ids(mask: pd.Series, limit: int = 8) -> str:
        ids = unique_df.loc[mask, "review_id"].tolist()
        if not ids:
            return "-"
        head = ", ".join(ids[:limit])
        return f"{head}（共 {len(ids)} 条）" if len(ids) > limit else head

    def check_competitor_col(col: str) -> str:
        parts = [f"{c['competitor']}: {c[col]}" for c in COMPETITOR_BENCHMARK_SPECS]
        return " | ".join(parts)

    waterproof_mask = (
        unique_df["feat_weather_waterproof"].astype(str) == "1"
        if "feat_weather_waterproof" in unique_df.columns
        else unique_df["review_text"].str.contains(
            r"\b(?:rain|waterproof|water[- ]?resistant|wet)\b", case=False, regex=True
        )
    )

    candidates = [
        (
            "CP-01",
            "可装 16 寸笔记本电脑（首屏主推候选）",
            unique_df["buyer_laptop_size_need"] == "16_inch",
            "16_inch",
            "supports_16_in",
        ),
        (
            "CP-02",
            "兼容 15.6 寸主流商务/办公本",
            unique_df["buyer_laptop_size_need"] == "15_6_inch",
            "15_6_inch",
            "supports_15_in",
        ),
        (
            "CP-03",
            "适配 13–15.0 寸日常通勤笔记本",
            unique_df["buyer_laptop_size_need"] == "up_to_15_inch",
            "up_to_15_inch",
            "supports_15_in",
        ),
        (
            "CP-04",
            "兼容 17 寸+ 超大游戏本/工作站",
            unique_df["buyer_laptop_size_need"] == "17_inch_plus",
            "17_inch_plus",
            "supports_16_in",
        ),
        (
            "CP-05",
            "日常通勤防雨防水保护",
            waterproof_mask,
            "weather_waterproof",
            "waterproof_claim",
        ),
        (
            "CP-06",
            "侧面独立拉链快取电脑（免开主仓）",
            unique_df["review_text"].str.contains(
                r"\b(?:side access|side zipper|quick access)\b", case=False, regex=True
            ),
            "side_quick_access",
            "side_quick_access",
        ),
    ]

    rows: List[Dict[str, Any]] = []
    for claim_id, claim_title, mask, spec_key, comp_col in candidates:
        cnt = int(mask.sum())
        pct = round(cnt / total * 100, 2) if total else 0.0
        spec_info = verified_claims[spec_key]
        status = spec_info["status"]
        default_decision = (
            "建议采纳"
            if status == "规格支持" and cnt > 0
            else ("严禁上线（拦截）" if status == "与规格冲突" else "暂缓（待补测试）")
        )
        sample_quote = ""
        if tags_by_id:
            matched_ids = unique_df.loc[mask, "review_id"].tolist()
            quotes = [
                f"{rid}: {tags_by_id[rid].get('evidence_quote', '')}"
                for rid in matched_ids[:2]
                if rid in tags_by_id and tags_by_id[rid].get("evidence_quote")
            ]
            sample_quote = " ; ".join(quotes)

        rows.append(
            {
                "卖点编号": claim_id,
                "候选卖点": claim_title,
                "目标型号": selected_model,
                "提及评论数": cnt,
                "样本占比(%)": pct,
                "质检状态": status,
                "自家规格核验依据": spec_info["citation"],
                "需补充材料/拦截说明": spec_info["missing_evidence"] or "无需补材，可进入排序",
                "竞品公开参数对比": check_competitor_col(comp_col),
                "溯源评论ID": sample_ids(mask),
                "代表原话摘录": sample_quote or "-",
                "产品核验确认": status == "规格支持",
                "市场最终决定": default_decision,
                "人工决策理由/备注": "",
                "复核人": "",
            }
        )

    return pd.DataFrame(rows)
