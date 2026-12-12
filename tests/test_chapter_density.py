import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from chapterize import adaptive_dp_segment


class GeneratedChapters(unittest.TestCase):
    def test_duration_and_stability(self):
        beats = [dict(start=20*i, end=20*(i+1), speaker="Speaker 0") for i in range(108)]
        cuts, _, _ = adaptive_dp_segment(np.ones((108, 1), dtype=np.float32), beats, 2160)
        bounds = [0, *cuts, 108]
        self.assertTrue(all(3 <= end - start <= 30 for start, end in zip(bounds, bounds[1:])))

        angles = [0.3 * (i // 12) for i in range(108)]
        vectors = np.array([(math.cos(t), math.sin(t)) for t in angles], dtype=np.float32)
        for scale in (4.9, 5, 5.1):
            cuts, _, _ = adaptive_dp_segment(vectors, beats, 2160, lam_scale=scale)
            self.assertEqual(cuts, list(range(12, 108, 12)))

    def test_silence_does_not_create_boundaries(self):
        beats = [dict(start=t, end=t+1, speaker="Host") for t in (0, 1, 2, 3, 4, 5, 1790, 1793, 1795, 1798)]
        cuts, _, _ = adaptive_dp_segment(np.ones((10, 1), dtype=np.float32), beats, 1800)
        self.assertEqual(cuts, [])
