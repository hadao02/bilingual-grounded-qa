import json
import tempfile
import unittest
from pathlib import Path

import grounding as d
from pilot_core import compare, record
from run_local import evaluate


def ex():
    return d.Example(
        "1",
        "doc",
        "Opened in 2018 after construction.",
        "When?",
        ("2018",),
        (("2018", 10),),
        "en_pos",
    )


class FakeTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, *args, **kwargs):
        return [7, 8, 9]

    def encode(self, text, **kwargs):
        return [10] * len(text)


class PilotTests(unittest.TestCase):
    def test_response_only_mask_and_limit(self):
        ids, labels = d.train_item(ex(), FakeTokenizer(), 8)
        self.assertEqual(ids, [7, 8, 9, 10, 10, 10, 10, 2])
        self.assertEqual(labels, [-100, -100, -100, 10, 10, 10, 10, 2])
        self.assertIsNone(d.train_item(ex(), FakeTokenizer(), 7))

    def test_exact_and_diagnostic(self):
        self.assertTrue(d.match(ex(), " 2018\n"))
        self.assertFalse(d.match(ex(), "2018."))
        self.assertEqual(record(ex(), "「2018」")["dequoted_correct"], 1)
        self.assertEqual(record(ex(), "「2018」")["correct"], 0)

    def test_counterfactual(self):
        edited = d.counterfactual(ex())
        self.assertEqual(edited.answers, ("2021",))
        self.assertFalse(d.match(edited, "2018"))
        self.assertTrue(d.match(edited, "2021"))

    def test_paired_cluster_comparison(self):
        a = {"en_pos": {"a": [0, 0], "b": [1]}, "zh_pos": {"z": [0, 0]}}
        b = {"en_pos": {"a": [1, 1], "b": [1]}, "zh_pos": {"z": [1, 1]}}
        ci = compare(a, b, ("en_pos", "zh_pos"))
        self.assertEqual(ci["n_distinct_articles"], 3)
        self.assertAlmostEqual(ci["low"], 0.5)
        self.assertAlmostEqual(ci["high"], 1.0)
        with self.assertRaises(ValueError):
            compare(a, {"en_pos": {}, "zh_pos": b["zh_pos"]}, ("en_pos", "zh_pos"))

    def test_evaluation_excludes_artificial_control(self):
        rows = [
            dict(
                key=str(i),
                article="a",
                passage="x",
                question="?",
                answers=["x"] if s.endswith("pos") else [],
                stratum=s,
                prediction="x",
            )
            for i, s in enumerate(d.STRATA)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            result = evaluate(path)
        self.assertAlmostEqual(result["macro_exact"], 2 / 3)
        self.assertEqual(result["zh_neg"]["correct"], 0)


if __name__ == "__main__":
    unittest.main()


class TrainingChecks(unittest.TestCase):
    def test_existing_destination(self):
        from run_local import train

        with self.assertRaises(FileExistsError):
            train(Path("unused"), "06b", Path("."))

    def test_first_step_logging(self):
        from io import StringIO
        from unittest.mock import MagicMock, patch
        import pilot_core

        torch = MagicMock()
        torch.nn.utils.clip_grad_norm_.return_value.item.return_value = 1.0
        model = MagicMock()
        model.return_value.loss.__mul__.return_value.detach.return_value.item.return_value = 0.25
        batch = [(ex(), ([1, 2, 3], [-100, 2, 3]))] * 8
        with (
            patch.dict("sys.modules", torch=torch, transformers=MagicMock()),
            patch.object(pilot_core, "UPDATES", 1),
            patch.object(pilot_core, "collate", return_value={}),
            patch("sys.stdout", new_callable=StringIO) as log,
        ):
            result = pilot_core.fit(model, None, batch, "06b")
        self.assertEqual(json.loads(log.getvalue())["step"], 1)
        self.assertEqual(result["target_tokens"], 16)
