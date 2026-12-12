"""Batch LLM client supporting DeepSeek, Gemini, and OpenAI-compatible APIs with strict JSON validation."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field, ValidationError

from .specs import STEP3_FEATURE_COLS


class Step1LLMItem(BaseModel):
    review_id: str
    buyer_laptop_size_need: Literal[
        "16_inch", "17_inch_plus", "15_6_inch", "up_to_15_inch", "none"
    ]
    evidence_quote: str = ""


class Step2LLMItem(BaseModel):
    review_id: str
    mentions_laptop_size: Literal["TRUE", "FALSE"]
    buyer_laptop_size_need: Literal[
        "16_inch",
        "17_inch_plus",
        "15_6_inch",
        "up_to_15_inch",
        "size_unspecified",
        "none",
    ]
    evidence_quote: str = ""


class Step3LLMItem(Step2LLMItem):
    feat_laptop_protection: Literal[0, 1] = Field(0)
    feat_pockets_organization: Literal[0, 1] = Field(0)
    feat_capacity_volume: Literal[0, 1] = Field(0)
    feat_carry_comfort: Literal[0, 1] = Field(0)
    feat_durability_hardware: Literal[0, 1] = Field(0)
    feat_weather_waterproof: Literal[0, 1] = Field(0)
    feat_travel_tech_features: Literal[0, 1] = Field(0)


STEP1_SYSTEM_PROMPT = """You are a strict e-commerce review semantic classifier.
Given a JSON array of backpack customer reviews (each containing ONLY review_id, review_title, review_text), classify each review's `buyer_laptop_size_need`.

Return ONLY a valid JSON array where each object has:
- "review_id": exact string from input
- "buyer_laptop_size_need": strictly one of ["16_inch", "17_inch_plus", "15_6_inch", "up_to_15_inch", "none"]
- "evidence_quote": short exact phrase (<= 100 chars) supporting your decision, or "" if none.

Rules:
1. Judge ONLY from `review_title` and `review_text` (never guess unstated specs).
2. Include both personal laptop statements ("my 16 inch MacBook") AND explicit laptop-sleeve/bag capacity statements in the review ("space for up to 16-inch laptop", "sleeve holds 15-inch laptop", "holds up to 17-inch laptop").
3. "16_inch": Explicitly mentions a 16-inch laptop (e.g., 16", 16 inch, 16-inch MacBook Pro). If both 15" and 16" laptop needs are mentioned, choose "16_inch".
4. "17_inch_plus": Explicitly mentions a 17", 17.3", 17.5", or 18"+ laptop. (If closed width like 16" is mentioned for a 17" laptop, still use "17_inch_plus").
5. "15_6_inch": Explicitly mentions a 15.4", 15.5", or 15.6" laptop.
6. "up_to_15_inch": Explicitly mentions a <=15.0" laptop (e.g., 11", 12", 13", 13.3", 14", 14.5", 15" laptop or MacBook Air/Pro 13/14/15).
7. "none": No laptop size need expressed! Ignore traps:
   - "16 oz" / "40 oz" water bottles -> "none"
   - "16 year old" / "16 yr old" / "15 years old" -> "none"
   - Backpack exterior dimensions ("17 inch length", "16 inch tall", "16\" torso", "16.5 inch height") -> "none"
   - Camera lenses ("16-35mm"), DSLR cameras, iPads/tablets without a laptop -> "none"
   - "15 years" durability -> "none"
   - Using a laptop sleeve strictly for folders/books with no laptop -> "none"
8. Cover every review_id in the batch with zero omissions or alterations."""


STEP2_SYSTEM_PROMPT = """You are a strict e-commerce review semantic classifier.
Given a JSON array of backpack customer reviews (each containing ONLY review_id, review_title, review_text), classify `mentions_laptop_size` and `buyer_laptop_size_need`.

Return ONLY a valid JSON array where each object has:
- "review_id": exact string from input
- "mentions_laptop_size": "TRUE" or "FALSE"
- "buyer_laptop_size_need": strictly one of ["16_inch", "17_inch_plus", "15_6_inch", "up_to_15_inch", "size_unspecified", "none"]
- "evidence_quote": short exact phrase (<= 100 chars) or ""

Strict definitions for `buyer_laptop_size_need` (judge ONLY from review_title and review_text, NEVER product_title):
1. "16_inch": Explicitly mentions a 16" laptop (e.g., 16", 16 inch, 16" MacBook Pro).
2. "17_inch_plus": Explicitly mentions 17", 17.3", 17.5", or 18"+ laptop (even if closed width like 16" is also noted).
3. "15_6_inch": Strictly 15.4", 15.5", or 15.6" laptop ONLY. Do NOT put plain 15" or 15-inch here.
4. "up_to_15_inch": Plain 15.0" or smaller laptop (11", 12", 13", 13.3", 14", 14.5", 15", "15 inch laptop", "15\" MacBook Pro").
5. "size_unspecified": Reviewer actually carries/intends to carry a laptop/MacBook/computer without stating an inch number (e.g., "fits my laptop", "ginormous work laptop", "my computer is small", "would have liked a laptop slot").
6. "none": Buyer has NO laptop need! Important boundaries:
   - General "electronics", "gear", cameras, drones, or iPad/tablet only -> "none"
   - Using the laptop sleeve only for books/folders/binders/weights, or "don't expect to put laptops", or merely criticizing an unused laptop pocket on a drone/hiking pack -> "none"
   - Unit/age/bag-dimension traps ("16 oz", "16 yr old", "17 inch length/tall") -> "none"

Strict rule for `mentions_laptop_size`:
- "TRUE" ONLY if the review mentions an explicit laptop inch size OR explicitly comments on laptop size/fit tightness (e.g., "full sized laptop", "ginormous work laptop", "larger laptops", "computer is small", "too small for the computer", "too tight for my laptop").
- "FALSE" if buyer merely says "fits my laptop" / "laptop fits perfectly" / "laptop bag" without discussing size/tightness/dimensions, or if `buyer_laptop_size_need` is "none"."""


STEP3_SYSTEM_PROMPT = STEP2_SYSTEM_PROMPT + """

Also extract 7 binary (0 or 1) demand features for each review (1 if explicitly praised, criticized, or requested; 0 if unmentioned; purely generic reviews like "great gift" or "love the color" are all 0):
- "feat_laptop_protection": 1 if review mentions laptop/computer fit, laptop sleeve/slot/compartment, carrying a laptop, or laptop padding/protection (note: if buyer_laptop_size_need is NOT "none", e.g. fitting/carrying a laptop, usually 1 unless laptop is only mentioned negatively/unrelated).
- "feat_pockets_organization": 1 if review mentions pockets, compartments, dividers, organizers, bottle holders, pen/cable slots, or quick/side access.
- "feat_capacity_volume": 1 if review mentions bag size/roominess/capacity ("size is perfect", "spacious", "roomy", "slim", "compact", "bulky", "too small", "carry-on", or fitting books/clothes/lunch/gear).
- "feat_carry_comfort": 1 if review mentions comfort/ergonomics ("comfortable", "lightweight", "light weight", strap padding, chafing, back ventilation, chest/waist straps, weight distribution). Do NOT mark 1 merely because a strap broke/ripped (that is durability).
- "feat_durability_hardware": 1 if review mentions build quality or hardware ("sturdy", "well made", "well constructed", "quality feel", "heavy duty", "flimsy", "cheap", fabric thickness/tearing, stitching, zippers, handles, longevity, warranty).
- "feat_weather_waterproof": 1 if review mentions rain protection, water resistance, waterproofing, rain cover, or water leaking in (carrying a water bottle alone is 0).
- "feat_travel_tech_features": 1 if review mentions built-in USB charging port/cable, luggage/trolley pass-through strap, TSA checkpoint-friendly design, RFID, or anti-theft/lockable pockets."""


def build_dynamic_batches(
    rows: Sequence[Dict[str, Any]],
    max_rows: int = 20,
    max_chars: int = 14000,
) -> List[List[Dict[str, Any]]]:
    """Group review rows into batches bounded by both item count and total characters."""
    batches: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    current_chars = 0

    for row in rows:
        payload = {
            "review_id": str(row["review_id"]),
            "review_title": str(row.get("review_title") or ""),
            "review_text": str(row.get("review_text") or ""),
        }
        row_chars = len(payload["review_title"]) + len(payload["review_text"]) + 60
        if current and (len(current) >= max_rows or current_chars + row_chars > max_chars):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(payload)
        current_chars += row_chars

    if current:
        batches.append(current)
    return batches


def extract_json_array(raw_text: str) -> List[Dict[str, Any]]:
    """Extract and parse a JSON array from LLM output, stripping optional code fences."""
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"LLM response is not a JSON array: {cleaned[:200]}")
        parsed = json.loads(cleaned[start : end + 1])

    if isinstance(parsed, dict):
        for key in ("items", "results", "data", "reviews"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break
    if not isinstance(parsed, list):
        raise ValueError("Parsed JSON is not a list")
    return parsed


def _call_gemini(
    api_key: str,
    model: str,
    system_prompt: str,
    user_payload: str,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=user_payload,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    return response.text or ""


def _call_openai_compatible(
    api_key: str,
    model: str,
    system_prompt: str,
    user_payload: str,
    base_url: Optional[str] = None,
) -> str:
    from openai import OpenAI

    kwargs: Dict[str, Any] = {"api_key": api_key}
    if base_url and base_url.strip():
        kwargs["base_url"] = base_url.strip()
    client = OpenAI(**kwargs)
    completion = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=4096,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
    )
    return completion.choices[0].message.content or ""


def test_api_connection(
    provider: Literal["gemini", "openai_compatible"],
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
) -> str:
    """Send a minimal 1-item ping to verify API key, endpoint, and JSON response."""
    if not api_key.strip():
        raise ValueError("请先填写 API Key。")
    ping_prompt = 'Return strictly a JSON array: [{"ok": true}]'
    if provider == "gemini":
        return _call_gemini(api_key.strip(), model.strip(), "Return JSON only.", ping_prompt)
    return _call_openai_compatible(
        api_key.strip(), model.strip(), "Return JSON only.", ping_prompt, base_url=base_url
    )


def _validate_items(
    raw_items: List[Dict[str, Any]],
    stage: Literal["step1", "step2", "step3"],
    expected_ids: set[str],
) -> Dict[str, Dict[str, Any]]:
    schema_cls = {"step1": Step1LLMItem, "step2": Step2LLMItem, "step3": Step3LLMItem}[stage]
    valid: Dict[str, Dict[str, Any]] = {}
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        rid = str(raw.get("review_id", "")).strip()
        if rid not in expected_ids:
            continue
        if stage in ("step2", "step3") and "mentions_laptop_size" in raw:
            raw["mentions_laptop_size"] = str(raw["mentions_laptop_size"]).strip().upper()
        if stage == "step3":
            for col in STEP3_FEATURE_COLS:
                if col in raw:
                    raw[col] = int(raw[col])
        try:
            validated = schema_cls.model_validate(raw)
            valid[rid] = validated.model_dump()
        except ValidationError:
            continue
    return valid


def classify_reviews_with_llm(
    rows: Sequence[Dict[str, Any]],
    stage: Literal["step1", "step2", "step3"],
    provider: Literal["gemini", "openai_compatible"],
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
    max_rows: int = 20,
    max_chars: int = 14000,
    checkpoint_path: Optional[Path] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run batched LLM semantic classification with checkpointing and single-row fallback."""
    if not api_key.strip():
        raise ValueError("API Key 不能为空，请在侧边栏或 .env 中配置有效的模型 API Key。")

    system_prompt = {
        "step1": STEP1_SYSTEM_PROMPT,
        "step2": STEP2_SYSTEM_PROMPT,
        "step3": STEP3_SYSTEM_PROMPT,
    }[stage]

    results: Dict[str, Dict[str, Any]] = {}
    if checkpoint_path and checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                rid = item.get("review_id")
                if rid:
                    results[rid] = item

    pending = [r for r in rows if str(r["review_id"]) not in results]
    batches = build_dynamic_batches(pending, max_rows=max_rows, max_chars=max_chars)
    total = len(rows)

    def invoke_once(batch_payload: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        user_msg = (
            "Classify the following reviews and return ONLY a JSON array:\n"
            + json.dumps(batch_payload, ensure_ascii=False)
        )
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                if provider == "gemini":
                    raw_text = _call_gemini(api_key.strip(), model.strip(), system_prompt, user_msg)
                else:
                    raw_text = _call_openai_compatible(
                        api_key.strip(),
                        model.strip(),
                        system_prompt,
                        user_msg,
                        base_url=base_url,
                    )
                parsed = extract_json_array(raw_text)
                expected = {item["review_id"] for item in batch_payload}
                validated = _validate_items(parsed, stage=stage, expected_ids=expected)
                if len(validated) == len(expected):
                    return validated
                if validated and len(batch_payload) > 1:
                    return validated
                raise ValueError(
                    f"Incomplete/invalid batch output: got {len(validated)}/{len(expected)}"
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM batch failed after 3 attempts: {last_err}")

    def persist_items(items: Iterable[Dict[str, Any]]) -> None:
        if not checkpoint_path:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint_path.open("a", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    if progress_cb:
        progress_cb(len(results), total, f"已加载缓存 {len(results)}/{total} 条")

    for idx, batch in enumerate(batches, start=1):
        try:
            batch_out = invoke_once(batch)
        except Exception:
            batch_out = {}

        missing = [item for item in batch if item["review_id"] not in batch_out]
        if missing:
            for single in missing:
                single_out = invoke_once([single])
                batch_out.update(single_out)

        results.update(batch_out)
        persist_items(batch_out.values())
        if progress_cb:
            progress_cb(
                len(results),
                total,
                f"批次 {idx}/{len(batches)} 完成：已处理 {len(results)}/{total} 条",
            )

    return results
