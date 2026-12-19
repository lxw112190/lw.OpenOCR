import copy
import unittest

from check_rec_rounding import compare


class CheckRounding(unittest.TestCase):
    def setUp(self):
        self.base = dict(config=dict(mode="full"), actual="avx2",
                         results=[dict(input=["page", 20, 10, "hash"], p50=10,
                                       items=[[0, 3, "OCR", 0.95, 0.9, [1, 2], [3, 4]]])])
        self.new = copy.deepcopy(self.base)
        self.row = self.new["results"][0]["items"][0]

    def test_only_rec_score(self):
        self.row[3] += 1e-6
        self.assertEqual(compare(self.base, self.new, 1e-5)["regions"], 1)
        self.row[3] += 1e-5
        with self.assertRaises(ValueError):
            compare(self.base, self.new, 1e-5)

    def test_acceptance_boundary(self):
        self.row[3] -= 1e-6
        self.assertEqual(compare(self.base, self.new, 1e-5, [0.5, 0.9])["regions"], 1)
        for a, b in [(self.base, self.new), (self.new, self.base)]:
            with self.assertRaisesRegex(ValueError, "crossed REC threshold 0.95"):
                compare(a, b, 1e-5, [0.5, 0.95])
        for threshold in [-1, 1.01, float("nan"), float("inf")]:
            with self.assertRaisesRegex(ValueError, "invalid acceptance threshold"):
                compare(self.base, self.new, 1e-5, [threshold])

    def test_rejections(self):
        for index, changed in enumerate([1, 2, "O CR", float("nan"), 0.901, [1, 3], []]):
            with self.subTest(index=index):
                old = self.row[index]
                self.row[index] = changed
                with self.assertRaises(ValueError):
                    compare(self.base, self.new, 1e-5)
                self.row[index] = old
        self.new["results"][0]["input"][3] = "other"
        with self.assertRaises(ValueError):
            compare(self.base, self.new, 1e-5)


if __name__ == "__main__":
    unittest.main()
