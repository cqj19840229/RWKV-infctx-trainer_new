from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).parent / "tools" / "eval_epochs_multitask.py"
)
SPEC = importlib.util.spec_from_file_location("eval_epochs_multitask", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class EvalEpochsMultitaskTests(unittest.TestCase):
    def test_checkpoint_name_parsing(self) -> None:
        parsed = MODULE.parse_checkpoint_name(
            Path("epoch=epoch=28-step=step=87.ckpt")
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.epoch, 28)
        self.assertEqual(parsed.step, 87)

    def test_prompt_uses_last_answer_as_target(self) -> None:
        record = {
            "text": [
                {"role": "system", "content": "SM2PROP"},
                {"role": "disease", "content": "['old']"},
                {"role": "smiles", "content": "CCO"},
                {"role": "disease", "content": "['new']"},
            ]
        }
        sample = MODULE.build_sample(record, 1)
        self.assertIsNotNone(sample)
        self.assertEqual(
            sample.prompt,
            "System: SM2PROP\n\nDisease: ['old']\n\nSMILES: CCO"
            "\n\nDisease: ",
        )
        self.assertEqual(sample.target_raw, "['new']")
        self.assertEqual(sample.task, "SM2PROP")

    def test_indication_prompt_ends_with_expected_prefix(self) -> None:
        record = {
            "text": [
                {"role": "system", "content": "fragment2indication"},
                {"role": "fragment", "content": "C1CC=CC=N1"},
                {"role": "indication", "content": "['呕吐']"},
            ]
        }
        sample = MODULE.build_sample(record, 1)
        self.assertTrue(sample.prompt.endswith("\n\nIndication: "))
        self.assertEqual(sample.target_labels, ["呕吐"])

    def test_label_parser_literal_and_fallback(self) -> None:
        labels, error = MODULE.parse_labels("['痤疮', '银屑病']")
        self.assertEqual(labels, ["痤疮", "银屑病"])
        self.assertFalse(error)

        labels, error = MODULE.parse_labels("【痤疮、银屑病；面部细纹】")
        self.assertEqual(labels, ["痤疮", "银屑病", "面部细纹"])
        self.assertFalse(error)

        labels, error = MODULE.parse_labels("[]")
        self.assertEqual(labels, [])
        self.assertTrue(error)

    def test_stop_truncation_and_repeat_role_detection(self) -> None:
        sample = MODULE.EvalSample(
            line_number=1,
            task="SM2PROP",
            prompt="System: SM2PROP\n\nDisease: ",
            target_raw="['痤疮']",
            target_labels=["痤疮"],
            answer_role="disease",
        )
        detail, counts = MODULE.evaluate_prediction(
            sample, "['痤疮']\n\nSystem: next"
        )
        self.assertEqual(detail["prediction_raw"], "['痤疮']")
        self.assertTrue(detail["repeat_role_error"])
        self.assertTrue(detail["exact_match"])
        self.assertEqual(counts, {"tp": 1, "fp": 0, "fn": 0})

    def test_micro_label_metrics(self) -> None:
        precision, recall, f1 = MODULE.precision_recall_f1(2, 1, 2)
        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 1 / 2)
        self.assertAlmostEqual(f1, 4 / 7)


if __name__ == "__main__":
    unittest.main()
