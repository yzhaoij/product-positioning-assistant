"""Domain specifications, deterministic rules, and schema validators."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

STEP1_SIZE_NEEDS: Tuple[str, ...] = (
    "16_inch",
    "17_inch_plus",
    "15_6_inch",
    "up_to_15_inch",
    "none",
)

STEP1_ABC_LABELS: Tuple[str, ...] = ("a", "b", "c")

STEP2_SIZE_NEEDS: Tuple[str, ...] = (
    "16_inch",
    "17_inch_plus",
    "15_6_inch",
    "up_to_15_inch",
    "size_unspecified",
    "none",
)

STEP2_FIT_LABELS: Tuple[str, ...] = ("a", "b", "c", "unknown_size")

BOOL_STRINGS: Tuple[str, ...] = ("TRUE", "FALSE")

STEP3_FEATURE_COLS: Tuple[str, ...] = (
    "feat_laptop_protection",
    "feat_pockets_organization",
    "feat_capacity_volume",
    "feat_carry_comfort",
    "feat_durability_hardware",
    "feat_weather_waterproof",
    "feat_travel_tech_features",
)

STEP3_FEATURE_LABELS_ZH: Dict[str, str] = {
    "feat_laptop_protection": "电脑适配与防摔保护",
    "feat_pockets_organization": "口袋分仓与收纳",
    "feat_capacity_volume": "整体容量与体积",
    "feat_carry_comfort": "背负舒适与减负",
    "feat_durability_hardware": "面料做工与拉链耐用度",
    "feat_weather_waterproof": "防雨防水能力",
    "feat_travel_tech_features": "USB/拉杆套/TSA/防盗设计",
}

SIZE_NEED_TO_REQUIRED_INCHES: Dict[str, float] = {
    "up_to_15_inch": 15.0,
    "15_6_inch": 15.6,
    "16_inch": 16.0,
    "17_inch_plus": 17.0,
}

DEFAULT_MODEL_MAX_INCHES: Dict[str, float] = {
    'Model_A_Standard_20L (max 15.0")': 15.0,
    'Model_B_Large_26L (max 16.0")': 16.0,
}

# Simulated internal new-product briefs for the positioning review workbench demo.
INTERNAL_PRODUCT_SPECS: Dict[str, Dict[str, object]] = {
    'Model_A_Standard_20L (max 15.0")': {
        "display_name": "标准版通勤包 Model A (20L)",
        "max_laptop_inches": 15.0,
        "spec_doc_ref": "内部规格书 v1.2 §2.1：独立加厚电脑隔层最大支持 15.0 英寸笔记本（15.6\" 及以上不可放入，强行放入无法拉合顶部拉链）。",
        "verified_claims": {
            "up_to_15_inch": {
                "status": "规格支持",
                "citation": "内部规格书 v1.2 §2.1：实测兼容 13\"–15.0\" 轻薄本与 MacBook Air/Pro 14\"–15\"。",
                "missing_evidence": "",
            },
            "15_6_inch": {
                "status": "与规格冲突",
                "citation": "内部规格书 v1.2 §2.1：电脑隔层上限 15.0 寸，15.6 寸厚机无法装入。",
                "missing_evidence": "禁止宣传适配 15.6 寸笔记本；若需覆盖请切换推广 Model B 加大版。",
            },
            "16_inch": {
                "status": "与规格冲突",
                "citation": "内部规格书 v1.2 §2.1：标准版上限 15.0 寸（仅 Model B 26L 加大版获批支持 16.0 寸）。",
                "missing_evidence": "严禁放入首屏卖点！需拦截并提示产品/市场修正型号对应关系。",
            },
            "17_inch_plus": {
                "status": "与规格冲突",
                "citation": "内部规格书 v1.2 §2.1：标准版上限 15.0 寸，不支持 17 寸及以上机型。",
                "missing_evidence": "禁止宣传兼容 17 寸游戏本/工作站。",
            },
            "weather_waterproof": {
                "status": "证据不足",
                "citation": "面料检测单 #WR-04：仅通过面料表层防泼水（DWR）测试，未完成暴雨淋水与拉链渗水测试。",
                "missing_evidence": "需产品部补充【IPX/淋雨测试报告】或明确改写为“日常防泼水”，不可宣传“完全防水/防暴雨”。",
            },
            "side_quick_access": {
                "status": "证据不足",
                "citation": "结构 BOM v1.2 仅写明“内置独立电脑夹层”，未说明是否配有侧面免开主仓快取拉链。",
                "missing_evidence": "需产品部确认结构图并补充【独立侧开口实测照片/说明】。",
            },
        },
    },
    'Model_B_Large_26L (max 16.0")': {
        "display_name": "加大版差旅包 Model B (26L)",
        "max_laptop_inches": 16.0,
        "spec_doc_ref": "内部规格书 v1.2 §3.1：加宽悬空防摔电脑仓最高支持 16.0 英寸 MacBook Pro 及 15.6 英寸商务本；17 寸以上不支持。",
        "verified_claims": {
            "up_to_15_inch": {
                "status": "规格支持",
                "citation": "内部规格书 v1.2 §3.1：向下兼容 13\"–15.0\" 常规笔记本。",
                "missing_evidence": "",
            },
            "15_6_inch": {
                "status": "规格支持",
                "citation": "内部规格书 v1.2 §3.1：实测兼容主流 15.6 寸商务本。",
                "missing_evidence": "",
            },
            "16_inch": {
                "status": "规格支持",
                "citation": "内部规格书 v1.2 §3.1：已通过 16.0\" MacBook Pro 装入与拉链闭合测试（Lab #LT-16）。",
                "missing_evidence": "",
            },
            "17_inch_plus": {
                "status": "与规格冲突",
                "citation": "内部规格书 v1.2 §3.1：最大仅支持到 16.0 英寸，17 寸及以上无法合上拉链。",
                "missing_evidence": "禁止宣传支持 17 寸及以上笔记本。",
            },
            "weather_waterproof": {
                "status": "证据不足",
                "citation": "面料检测单 #WR-04：仅含表层防泼水描述，无防水压及接缝压胶测试记录。",
                "missing_evidence": "需产品部补充【防水压/防雨罩配置确认】。",
            },
            "side_quick_access": {
                "status": "证据不足",
                "citation": "结构 BOM v1.2 未标注侧拉链快取开口。",
                "missing_evidence": "需产品部确认是否有侧边快取结构。",
            },
        },
    },
}

# Reference public competitor data (unlisted specs MUST remain "未知 (Unknown)").
COMPETITOR_BENCHMARK_SPECS: List[Dict[str, str]] = [
    {
        "competitor": "Fjällräven Räven 20",
        "supports_15_in": "支持（官方标称 15\"）",
        "supports_16_in": "未知 (Unknown)",
        "waterproof_claim": "防泼水（G-1000 HeavyDuty 面料，非完全防水）",
        "side_quick_access": "未知 (Unknown)",
    },
    {
        "competitor": "Osprey Arcane Large Daypack",
        "supports_15_in": "支持",
        "supports_16_in": "支持（官方标称适配多数 16\" 笔记本）",
        "waterproof_claim": "PFC-free DWR 防泼水",
        "side_quick_access": "未知 (Unknown)",
    },
    {
        "competitor": "Gregory Rhune 20",
        "supports_15_in": "支持",
        "supports_16_in": "未知 (Unknown)",
        "waterproof_claim": "未知 (Unknown)",
        "side_quick_access": "未知 (Unknown)",
    },
]


def parse_model_max_inches(target_model: str) -> float:
    """Extract maximum supported laptop size in inches from a target_model label."""
    if target_model in DEFAULT_MODEL_MAX_INCHES:
        return DEFAULT_MODEL_MAX_INCHES[target_model]
    match = re.search(r"max\s*(\d+(?:\.\d+)?)\s*\"?", target_model or "", flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    raise ValueError(f"Cannot parse max laptop size from target_model: {target_model!r}")


def derive_is_16_inch_explicit(buyer_laptop_size_need: str) -> str:
    """Deterministically derive is_16_inch_explicit ('TRUE'|'FALSE') from size need."""
    return "TRUE" if buyer_laptop_size_need == "16_inch" else "FALSE"


def derive_step1_abc_label(buyer_laptop_size_need: str, target_model: str) -> str:
    """Deterministically compute Step 1 label ('a'|'b'|'c') from size need and model limit."""
    if buyer_laptop_size_need == "none":
        return "c"
    if buyer_laptop_size_need not in SIZE_NEED_TO_REQUIRED_INCHES:
        raise ValueError(f"Invalid Step 1 buyer_laptop_size_need: {buyer_laptop_size_need!r}")
    max_inches = parse_model_max_inches(target_model)
    required_inches = SIZE_NEED_TO_REQUIRED_INCHES[buyer_laptop_size_need]
    return "a" if required_inches <= max_inches else "b"


def derive_fit_for_standard_15in(
    buyer_laptop_size_need: str,
    target_model: str = 'Model_A_Standard_20L (max 15.0")',
) -> str:
    """Deterministically compute Step 2/3 fit label ('a'|'b'|'c'|'unknown_size')."""
    if buyer_laptop_size_need == "none":
        return "c"
    if buyer_laptop_size_need == "size_unspecified":
        return "unknown_size"
    return derive_step1_abc_label(buyer_laptop_size_need, target_model)


def normalize_bool_str(value: object) -> str:
    """Normalize boolean-like input strictly to 'TRUE' or 'FALSE'."""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    text = str(value).strip().upper()
    if text in ("TRUE", "1", "YES"):
        return "TRUE"
    if text in ("FALSE", "0", "NO"):
        return "FALSE"
    raise ValueError(f"Cannot normalize boolean string: {value!r}")
