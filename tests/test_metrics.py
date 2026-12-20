"""Run with: python -m unittest discover tests"""

import unittest

import numpy as np

from sv.eval.metrics import get_error_rates


class GetErrorRatesTest(unittest.TestCase):
    def check(self, scores, labels, fpr, fnr, thresholds):
        actual = get_error_rates(scores, labels)
        for got, expected in zip(actual, (fpr, fnr, thresholds)):
            np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_hand_computed(self):
        # Unsorted on purpose: labels must stay with their scores.
        self.check(
            scores=[0.1, 0.9, 0.6, 0.4, 0.3, 0.8],
            labels=[0, 1, 0, 1, 0, 1],
            fpr=[0, 0, 0, 1/3, 1/3, 2/3, 1],
            fnr=[1, 2/3, 1/3, 1/3, 0, 0, 0],
            thresholds=[np.inf, 0.9, 0.8, 0.6, 0.4, 0.3, 0.1],
        )

    def test_tie_order_does_not_matter(self):
        for labels in ([1, 1, 0, 0], [1, 0, 1, 0]):
            with self.subTest(labels=labels):
                self.check(
                    scores=[0.9, 0.5, 0.5, 0.1],
                    labels=labels,
                    fpr=[0, 0, 0.5, 1],
                    fnr=[1, 0.5, 0, 0],
                    thresholds=[np.inf, 0.9, 0.5, 0.1],
                )

    def test_all_scores_identical(self):
        # Only two outcomes exist: reject all or accept all.
        self.check(
            scores=[0.5, 0.5, 0.5, 0.5],
            labels=[1, 0, 1, 0],
            fpr=[0, 1],
            fnr=[1, 0],
            thresholds=[np.inf, 0.5],
        )

    def test_invalid_input(self):
        cases = {
            "length": ([0.1, 0.2], [1]),
            "nan": ([0.1, np.nan], [0, 1]),
            "bad label": ([0.1, 0.2, 0.3], [0, 1, 2]),
            "one class": ([0.1, 0.2], [1, 1]),
            "empty": ([], []),
        }
        for name, (scores, labels) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                get_error_rates(scores, labels)


if __name__ == "__main__":
    unittest.main()
