import unittest
from evaluation import evaluate, polarity


class MetricsTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(polarity({"NORMAL": 1, "PNEUMONIA": 0}), -1)
        self.assertEqual(polarity({"NORMAL": 0, "PNEUMONIA": 1}), 1)
        with self.assertRaises(ValueError):
            polarity({})

    def test_equality_and_missing_class(self):
        result = evaluate([dict(label="NORMAL", score=".5")], .5)
        self.assertEqual(result["FP"], 1)
        self.assertIsNone(result["Sensitivity"])

    def test_invalid(self):
        for score in ("nan", "inf", "1.01", "-1"):
            with self.assertRaises(ValueError):
                evaluate([dict(label="NORMAL", score=score)], .5)
