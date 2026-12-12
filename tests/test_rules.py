"""Unit tests for deterministic rules, batching, and Step 1 pipeline."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.evaluator import evaluate_step1, evaluate_step2_or_step3
from src.llm_client import build_dynamic_batches, extract_json_array
from src.pipeline import apply_step1_rules, apply_step2_or_step3_rules, compute_step1_summary
from src.specs import (
    derive_fit_for_standard_15in,
    derive_is_16_inch_explicit,
    derive_step1_abc_label,
)


class TestDeterministicRules(unittest.TestCase):
    def test_step1_abc_derivation(self) -> None:
        model_a = 'Model_A_Standard_20L (max 15.0")'
        model_b = 'Model_B_Large_26L (max 16.0")'

        self.assertEqual(derive_step1_abc_label("up_to_15_inch", model_a), "a")
        self.assertEqual(derive_step1_abc_label("15_6_inch", model_a), "b")
        self.assertEqual(derive_step1_abc_label("16_inch", model_a), "b")
        self.assertEqual(derive_step1_abc_label("17_inch_plus", model_a), "b")
        self.assertEqual(derive_step1_abc_label("none", model_a), "c")

        self.assertEqual(derive_step1_abc_label("up_to_15_inch", model_b), "a")
        self.assertEqual(derive_step1_abc_label("15_6_inch", model_b), "a")
        self.assertEqual(derive_step1_abc_label("16_inch", model_b), "a")
        self.assertEqual(derive_step1_abc_label("17_inch_plus", model_b), "b")
        self.assertEqual(derive_step1_abc_label("none", model_b), "c")

    def test_is_16_inch_explicit(self) -> None:
        self.assertEqual(derive_is_16_inch_explicit("16_inch"), "TRUE")
        for other in ("17_inch_plus", "15_6_inch", "up_to_15_inch", "none"):
            self.assertEqual(derive_is_16_inch_explicit(other), "FALSE")

    def test_step2_fit_derivation(self) -> None:
        self.assertEqual(derive_fit_for_standard_15in("size_unspecified"), "unknown_size")
        self.assertEqual(derive_fit_for_standard_15in("none"), "c")
        self.assertEqual(derive_fit_for_standard_15in("16_inch"), "b")
        self.assertEqual(derive_fit_for_standard_15in("up_to_15_inch"), "a")

    def test_dynamic_batching_and_json_extract(self) -> None:
        rows = [
            {"review_id": f"R_{i}", "review_title": "T", "review_text": "x" * 1000}
            for i in range(5)
        ]
        batches = build_dynamic_batches(rows, max_rows=3, max_chars=2500)
        self.assertEqual(len(batches), 3)
        self.assertNotIn("product_title", batches[0][0])

        parsed = extract_json_array('```json\n[{"review_id": "R_1"}]\n```')
        self.assertEqual(parsed[0]["review_id"], "R_1")

    def test_pipeline_and_evaluator_end_to_end(self) -> None:
        input_df = pd.DataFrame(
            [
                {
                    "review_id": "R1",
                    "target_model": 'Model_B_Large_26L (max 16.0")',
                    "product_title": "Bag",
                    "review_title": "16 inch fit",
                    "review_text": "Fits 16 inch MacBook",
                },
                {
                    "review_id": "R2",
                    "target_model": 'Model_A_Standard_20L (max 15.0")',
                    "product_title": "Bag 16 inch",
                    "review_title": "Bottle",
                    "review_text": "16 oz bottle fits",
                },
            ]
        )
        tags = {
            "R1": {"review_id": "R1", "buyer_laptop_size_need": "16_inch"},
            "R2": {"review_id": "R2", "buyer_laptop_size_need": "none"},
        }
        pred_df = apply_step1_rules(input_df, tags)
        summary = compute_step1_summary(pred_df)
        self.assertEqual(summary["abc_counts"], {"a": 1, "b": 0, "c": 1})
        self.assertEqual(summary["explicit_16_count"], 1)

        gt_df = pred_df.copy()
        res = evaluate_step1(pred_df, gt_df)
        self.assertEqual(res["summary_metrics"]["joint_all_3_accuracy_pct"], 100.0)

    def test_step3_pipeline_and_evaluator(self) -> None:
        input_df = pd.DataFrame(
            [
                {
                    "review_id": "S2_1",
                    "target_model": 'Model_A_Standard_20L (max 15.0")',
                    "product_title": "Bag",
                    "review_title": "Tight for 16",
                    "review_text": "16 inch MacBook barely fits, great USB port",
                }
            ]
        )
        tags = {
            "S2_1": {
                "review_id": "S2_1",
                "mentions_laptop_size": "TRUE",
                "buyer_laptop_size_need": "16_inch",
                "feat_laptop_protection": 1,
                "feat_pockets_organization": 0,
                "feat_capacity_volume": 0,
                "feat_carry_comfort": 0,
                "feat_durability_hardware": 0,
                "feat_weather_waterproof": 0,
                "feat_travel_tech_features": 1,
            }
        }
        pred_df = apply_step2_or_step3_rules(input_df, tags, include_step3_features=True)
        self.assertEqual(pred_df.loc[0, "fit_for_standard_15in"], "b")
        self.assertEqual(pred_df.loc[0, "is_16_inch_explicit"], "TRUE")
        res = evaluate_step2_or_step3(pred_df, pred_df.copy(), include_step3_features=True)
        self.assertEqual(res["joint_exact_accuracy_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
