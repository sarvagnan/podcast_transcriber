import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import voice_audit
import voice_experiment

if find_spec("scipy"):
    import voice_recluster as rc


class VoiceSamples(unittest.TestCase):
    def test_only_constant_low_scores_trigger_flat_region(self):
        probs = np.zeros((32, 2))
        probs[:10, 0] = 0.95
        probs[10:22, 1] = np.arange(12) / 100
        self.assertEqual(voice_audit.flat_regions(probs, 1), [(22, 32)])

    def test_short_turns_and_pauses_break_windows(self):
        words = [
            {"start": a, "end": b} for a, b in [(0, 2), (2, 2.2), (2.2, 4), (8, 10)]
        ]
        samples = list(voice_experiment.spans(words, [1, 0, 1, 1], [1] * 4))
        self.assertEqual([(s[0], s[1]) for s in samples], [(0, 1), (2, 3), (3, 4)])


@unittest.skipUnless(find_spec("scipy"), "Requires the optional clustering environment")
class VoiceClusters(unittest.TestCase):
    def test_largest_overlap_gets_original_id_and_tiny_groups_stay_put(self):
        groups = np.array([1, 1, 1, 2, 2, 2, 3, 3])
        ids = np.array([0, 0, 0, 0, 0, 0, 2, 1])
        weights = np.array([2, 1, 1, 10, 1, 1, 1, 1])
        aligned = rc.aligned_groups(groups, ids, weights)
        np.testing.assert_array_equal(aligned, [8, 8, 8, 0, 0, 0, 2, 1])

    def test_new_ids_require_three_shared_samples(self):
        a = np.array([8, 8, 8, 8, 8, 1])
        b = np.array([9, 9, 9, 8, 8, 1])
        result = rc.agree(np.zeros(6, dtype=int), a, b)
        np.testing.assert_array_equal(result, [8, 8, 8, 0, 0, 1])

    def test_repeatable_pairs_and_exclusions(self):
        parts = np.array([[i, i + 1, 0, 20 * i, 20 * i + 2, 1] for i in range(6)])
        predictions = {name: np.zeros(6, dtype=int) for name in rc.PRIMARY}
        predictions["ecapa"][0] = 1
        pairs = rc.compare_pairs("show", parts, predictions)
        self.assertEqual(pairs, rc.compare_pairs("show", parts, predictions))
        labels = {
            p["id"]: "unsure" if p["group"] == "control" else "different" for p in pairs
        }
        scores = rc.score_pairs(pairs, labels)
        self.assertEqual(scores["control"], {"excluded": 1})
        self.assertEqual(scores["disagreement"]["ecapa"], 1)
        self.assertEqual(scores["disagreement"]["confidence"], 0)
