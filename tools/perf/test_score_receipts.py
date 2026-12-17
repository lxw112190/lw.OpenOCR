"""Small deterministic checks for the optional receipt evaluation dependencies."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from score_receipts import align, compare, distance, polygon


class ReceiptMetrics(unittest.TestCase):
    def test_threshold_and_unique_assignment(self):
        box = polygon([0, 0, 10, 0, 10, 10, 0, 10])
        half = polygon([0, 0, 5, 0, 5, 10, 0, 10])
        self.assertEqual(align([box], []), {})
        self.assertEqual(align([box], [half]), {0: (0, .5)})
        self.assertEqual(len(align([box, box], [box])), 1)
        self.assertEqual(distance("甲乙", "丙乙一"), 2)

    def test_penalties_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"a.ppm").write_bytes(b"sample")
            (folder/"a.csv").write_text("0,0,9,0,9,9,0,9,A,B\n10,0,19,0,19,9,10,9,X\n")
            source = ["a.ppm", 32, 10, hashlib.sha256(b"sample").hexdigest()]
            hit = [0, 15, "a,b", .8, .9, [0,0,9,0,9,9,0,9]]
            extra = [0, 15, "Z", .9, .9, [20,0,29,0,29,9,20,9]]
            def report(items):
                return dict(config=dict(mode="full"), results=[dict(input=source, items=items)])
            score = compare(report([hit, extra]), report([extra, hit]), folder)
            self.assertEqual(score["base"]["raw"]["edits"], 4)
            self.assertEqual(score["base"]["casefold"]["cer"], .5)
            self.assertEqual(score["base"]["casefold"]["line_rate"], .5)
            self.assertEqual(score["predictions"]["text_changes"], 0)
            self.assertEqual(score["base"]["iou_per_reference"], .5)


if __name__ == "__main__":
    unittest.main()
