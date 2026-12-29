"""Run with: python -m unittest discover tests"""

import math
import unittest

import torch

from sv.features.fbank import LogMelFbank


def hz_to_mel(hz: float) -> float:
    return 2595 * math.log10(1 + hz / 700)


class LogMelFbankTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.fbank = LogMelFbank()
        self.noise = 0.1 * torch.randn(2, 48_000)  # 3 s

    def assert_close(self, actual, expected, atol):
        torch.testing.assert_close(actual, expected, rtol=0, atol=atol)

    def test_shape(self):
        # 300 hops, plus one frame because the first is centered on sample 0
        self.assertEqual(self.fbank(self.noise).shape, (2, 80, 301))

    def test_each_band_has_zero_mean(self):
        means = self.fbank(self.noise).mean(dim=-1)
        self.assert_close(means, torch.zeros(2, 80), atol=1e-5)

    def test_volume_does_not_matter(self):
        # Not exact: the constant inside the log does not scale with volume
        self.assert_close(self.fbank(0.5 * self.noise), self.fbank(self.noise), atol=0.01)

    def test_silence_is_finite(self):
        self.assertTrue(self.fbank(torch.zeros(1, 48_000)).isfinite().all())

    def test_tone_lands_in_the_right_band(self):
        # 80 band centers, evenly spaced in mel between the 20 and 7600 Hz edges
        centers = torch.linspace(hz_to_mel(20), hz_to_mel(7600), 82)[1:-1]
        time = torch.arange(48_000) / 16_000
        for hz in (500, 1000, 4000):
            with self.subTest(hz=hz):
                tone = 0.1 * torch.sin(2 * math.pi * hz * time)
                tone[:24_000] = 0  # a steady tone would be removed with the mean
                features = self.fbank(tone.unsqueeze(0))[0]
                expected = (centers - hz_to_mel(hz)).abs().argmin()
                self.assertEqual(features[:, 250].argmax(), expected)


if __name__ == "__main__":
    unittest.main()
