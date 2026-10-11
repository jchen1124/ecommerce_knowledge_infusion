import json
import tempfile
import unittest
from pathlib import Path

from src.evaluate import evaluate_file
from src.model_runner import DEFAULT_MODEL, DEFAULT_MODEL_REVISION
from src.output_parser import parse_prediction, safe_parse_prediction
from src.prompts import build_messages, load_guide, retrieve_guide_entry


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = load_guide(PROJECT_ROOT / "knowledge" / "attribute_guide.json")
        cls.record = {
            "input": json.dumps(
                {
                    "product title": "Blue floral shirt",
                    "product description": "A shirt with a floral print.",
                    "target attributes": "Pattern",
                }
            )
        }

    def test_baseline_does_not_include_knowledge(self):
        messages = build_messages("baseline", self.record)
        prompt = messages[1]["content"]
        self.assertNotIn("Attribute knowledge guide", prompt)
        self.assertNotIn("Retrieved attribute knowledge", prompt)
        self.assertIn("Target attribute: pattern", prompt)

    def test_all_conditions_share_strict_span_and_json_rules(self):
        for condition in ("baseline", "whole_guide", "shallow", "semi_deep"):
            guide = None if condition == "baseline" else self.guide
            messages = build_messages(condition, self.record, guide)
            combined_prompt = "\n".join(message["content"] for message in messages)
            self.assertIn("shortest span", combined_prompt)
            self.assertIn("Never output bare None", combined_prompt)

    def test_whole_guide_contains_all_entries(self):
        messages = build_messages("whole_guide", self.record, self.guide)
        prompt = messages[1]["content"]
        self.assertIn("Attribute knowledge guide", prompt)
        for attribute in self.guide:
            self.assertIn(f'"{attribute}":', prompt)

    def test_shallow_retrieves_matching_entry(self):
        messages = build_messages("shallow", self.record, self.guide)
        prompt = messages[1]["content"]
        self.assertIn("Retrieved attribute knowledge", prompt)
        self.assertIn('"pattern":{', prompt)
        self.assertNotIn('"type":{', prompt)

    def test_alias_retrieval(self):
        match = retrieve_guide_entry("surface pattern", self.guide)
        self.assertEqual(list(match), ["pattern"])

    def test_semi_deep_requests_intermediate_fields(self):
        messages = build_messages("semi_deep", self.record, self.guide)
        prompt = messages[1]["content"]
        self.assertIn('"expected_type"', prompt)
        self.assertIn('"normalization_rule"', prompt)
        self.assertIn('"raw_value"', prompt)
        self.assertIn("must quote supporting product text", prompt)

    def test_preliminary_model_is_pinned(self):
        self.assertEqual(DEFAULT_MODEL, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(
            DEFAULT_MODEL_REVISION,
            "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        )


class OutputParserTests(unittest.TestCase):
    def test_parses_json_code_fence(self):
        result = parse_prediction(
            """```json
{"attribute":"pattern","value":"floral","source":"product title"}
```"""
        )
        self.assertEqual(result["value"], "floral")

    def test_rejects_missing_field(self):
        result = safe_parse_prediction('{"attribute":"pattern","value":"floral"}')
        self.assertFalse(result.valid)
        self.assertIn("source", result.error)

    def test_rejects_explanatory_text(self):
        result = safe_parse_prediction(
            'Answer: {"attribute":"pattern","value":"floral","source":"product title"}'
        )
        self.assertFalse(result.valid)

    def test_semi_deep_requires_intermediate_fields(self):
        result = safe_parse_prediction(
            '{"attribute":"pattern","value":"floral","source":"product title"}',
            condition="semi_deep",
        )
        self.assertFalse(result.valid)
        self.assertIn("expected_type", result.error)


class EvaluationTests(unittest.TestCase):
    def test_scores_prediction_against_any_gold_extraction(self):
        result = {
            "record_id": "example",
            "condition": "baseline",
            "model": "test-model",
            "target_attribute": "type",
            "gold_output": json.dumps(
                [
                    {
                        "attribute": "type",
                        "value": "boot",
                        "source": "product title",
                    },
                    {
                        "attribute": "type",
                        "value": "boots",
                        "source": "product description",
                    },
                ]
            ),
            "parse": {
                "valid": True,
                "prediction": {
                    "attribute": "type",
                    "value": "boots",
                    "source": "product description",
                },
                "error": None,
            },
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps(result) + "\n", encoding="utf-8")
            report = evaluate_file(path)

        self.assertEqual(report["overall"]["normalized_exact_match"], 1.0)
        self.assertEqual(report["overall"]["source_accuracy"], 1.0)
        self.assertEqual(report["overall"]["joint_value_source_accuracy"], 1.0)
        self.assertEqual(report["overall"]["token_f1"], 1.0)
        self.assertEqual(report["macro_over_attributes"]["attribute_count"], 1)
        self.assertEqual(
            report["macro_over_attributes"]["normalized_exact_match"], 1.0
        )

    def test_invalid_output_gets_no_missing_detection_credit(self):
        result = {
            "record_id": "missing-example",
            "condition": "baseline",
            "model": "test-model",
            "target_attribute": "pattern",
            "gold_output": json.dumps(
                [{"attribute": "pattern", "value": "None", "source": "None"}]
            ),
            "parse": {
                "valid": False,
                "prediction": None,
                "error": "invalid JSON",
            },
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps(result) + "\n", encoding="utf-8")
            report = evaluate_file(path)

        self.assertEqual(
            report["overall"]["missing_value_detection_accuracy"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
