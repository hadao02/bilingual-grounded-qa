import unittest
from types import SimpleNamespace
from quotes import record, ABSTAIN


class EvidenceTests(unittest.TestCase):
    def test_plausible_but_wrong(self):
        trip = SimpleNamespace(passage="From Taipei to Tainan", answers=["Tainan"])
        wrong = record(trip, "Taipei")
        self.assertEqual(wrong["supported_string"], 1)
        self.assertEqual(wrong["correct"], 0)
        self.assertEqual(record(trip, "Tainan")["correct"], 1)

    def test_quotation_marks_change_strict_match(self):
        city = SimpleNamespace(passage="終點是臺南。", answers=["臺南"])
        result = record(city, "「臺南」")
        self.assertEqual(result["correct"], 0)
        self.assertEqual(result["dequoted_correct"], 1)

    def test_unanswerable(self):
        missing = SimpleNamespace(passage="Departure tomorrow", answers=[])
        self.assertEqual(record(missing, ABSTAIN)["correct"], 1)
        self.assertEqual(record(missing, "tomorrow")["false_answer"], 1)


if __name__ == "__main__":
    unittest.main()
